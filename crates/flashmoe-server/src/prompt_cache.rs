//! Hybrid RAM + NVMe Radix Prompt Cache for GDN + Attention + EAGLE-3 states.

use anyhow::{Context, Result};
use flashmoe_core::prompt_state::{KvEdgeData, SessionCheckpoint};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

pub const DEFAULT_RAM_BUDGET_BYTES: usize = 768 * 1024 * 1024;
pub const DEFAULT_DISK_BUDGET_BYTES: u64 = 16 * 1024 * 1024 * 1024;

#[derive(Clone)]
pub enum EdgeBacking {
    None,
    InRam {
        data: Arc<KvEdgeData>,
        bytes: usize,
        persisted: bool,
    },
    OnDisk {
        path: PathBuf,
        bytes: usize,
    },
}

#[derive(Clone)]
pub enum CkptBacking {
    None,
    InRam {
        data: Arc<SessionCheckpoint>,
        bytes: usize,
        persisted: bool,
    },
    OnDisk {
        path: PathBuf,
        bytes: usize,
    },
}

struct RadixNode {
    id: u64,
    parent: Option<u64>,
    tokens: Vec<u32>,
    total_len: usize,
    children: Vec<u64>,
    kv_edge: EdgeBacking,
    checkpoint: CkptBacking,
    last_used: u64,
    hits: u64,
}

#[derive(Serialize, Deserialize)]
struct PersistedNode {
    id: u64,
    parent: Option<u64>,
    tokens: Vec<u32>,
    total_len: usize,
    children: Vec<u64>,
    edge_file: Option<String>,
    edge_bytes: usize,
    ckpt_file: Option<String>,
    ckpt_bytes: usize,
    last_used: u64,
    hits: u64,
}

#[derive(Serialize, Deserialize)]
struct PersistedIndex {
    version: u32,
    next_id: u64,
    clock: u64,
    nodes: Vec<PersistedNode>,
}

enum DiskCmd {
    WriteEdge {
        path: PathBuf,
        data: Arc<KvEdgeData>,
    },
    WriteCkpt {
        path: PathBuf,
        data: Arc<SessionCheckpoint>,
    },
    RemoveFile(PathBuf),
    WriteIndex {
        path: PathBuf,
        bytes: Vec<u8>,
    },
    Shutdown,
}

pub struct CacheLookup {
    /// Deepest node whose token prefix matches `prompt[..lcp_len]`.
    pub lcp_len: usize,
    /// Deepest node `<= lcp_len` that actually has a restorable `SessionCheckpoint`.
    pub checkpoint_node_id: Option<u64>,
    pub checkpoint_len: usize,
    /// Ordered edge node IDs from root child down to `checkpoint_node_id`.
    pub path_node_ids: Vec<u64>,
}

#[derive(Clone)]
pub struct SpliceBlock {
    pub tokens: Vec<u32>,
    pub edge: Arc<KvEdgeData>,
    pub ckpt: Arc<SessionCheckpoint>,
    last_used: u64,
}

pub struct PromptCache {
    cache_dir: PathBuf,
    ram_budget: usize,
    disk_budget: u64,
    ram_used: usize,
    disk_used: u64,
    next_id: u64,
    clock: u64,
    nodes: HashMap<u64, RadixNode>,
    splice_blocks: HashMap<u64, SpliceBlock>,
    disk_tx: Option<Sender<DiskCmd>>,
    disk_join: Option<JoinHandle<()>>,
}

impl Drop for PromptCache {
    fn drop(&mut self) {
        self.flush_index();
        if let Some(tx) = self.disk_tx.take() {
            let _ = tx.send(DiskCmd::Shutdown);
        }
        if let Some(join) = self.disk_join.take() {
            let _ = join.join();
        }
    }
}

impl PromptCache {
    pub fn open(model_key: &str, base_dir: Option<PathBuf>, ram_budget: usize, disk_budget: u64) -> Result<Self> {
        let root_dir = base_dir.unwrap_or_else(default_cache_root);
        let cache_dir = root_dir.join(sanitize_key(model_key));
        fs::create_dir_all(&cache_dir).context("create prompt cache dir")?;

        let (tx, rx) = mpsc::channel::<DiskCmd>();
        let join = std::thread::Builder::new()
            .name("flashmoe-cache-io".into())
            .spawn(move || {
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        DiskCmd::WriteEdge { path, data, .. } => {
                            let bytes = data.to_bytes();
                            let _ = write_atomic(&path, &bytes);
                        }
                        DiskCmd::WriteCkpt { path, data, .. } => {
                            let bytes = data.to_bytes();
                            let _ = write_atomic(&path, &bytes);
                        }
                        DiskCmd::RemoveFile(path) => {
                            let _ = fs::remove_file(&path);
                        }
                        DiskCmd::WriteIndex { path, bytes } => {
                            let _ = write_atomic(&path, &bytes);
                        }
                        DiskCmd::Shutdown => break,
                    }
                }
            })
            .context("spawn cache IO thread")?;

        let mut cache = Self {
            cache_dir,
            ram_budget,
            disk_budget,
            ram_used: 0,
            disk_used: 0,
            next_id: 1,
            clock: 1,
            nodes: HashMap::new(),
            splice_blocks: HashMap::new(),
            disk_tx: Some(tx),
            disk_join: Some(join),
        };
        cache.nodes.insert(
            0,
            RadixNode {
                id: 0,
                parent: None,
                tokens: Vec::new(),
                total_len: 0,
                children: Vec::new(),
                kv_edge: EdgeBacking::None,
                checkpoint: CkptBacking::None,
                last_used: 0,
                hits: 0,
            },
        );
        cache.load_index();
        Ok(cache)
    }

    pub fn ram_used(&self) -> usize {
        self.ram_used
    }

    pub fn disk_used(&self) -> u64 {
        self.disk_used
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn insert_splice_block(
        &mut self,
        tokens: Vec<u32>,
        edge: Arc<KvEdgeData>,
        ckpt: Arc<SessionCheckpoint>,
    ) {
        if tokens.len() < 512 {
            return;
        }
        let h = hash_tokens(&tokens);
        self.clock += 1;
        let now = self.clock;
        if self.splice_blocks.len() >= 32 && !self.splice_blocks.contains_key(&h) {
            if let Some(lru_k) = self
                .splice_blocks
                .iter()
                .min_by_key(|(_, b)| b.last_used)
                .map(|(k, _)| *k)
            {
                self.splice_blocks.remove(&lru_k);
            }
        }
        self.splice_blocks.insert(
            h,
            SpliceBlock {
                tokens,
                edge,
                ckpt,
                last_used: now,
            },
        );
    }

    pub fn find_splice_match(&mut self, tail: &[u32], min_len: usize) -> Option<(usize, Arc<SpliceBlock>)> {
        if tail.len() < min_len || self.splice_blocks.is_empty() {
            return None;
        }
        self.clock += 1;
        let now = self.clock;
        let mut best: Option<(usize, u64, usize)> = None;
        for (&key, blk) in &self.splice_blocks {
            if blk.tokens.len() < min_len || blk.tokens.len() > tail.len() {
                continue;
            }
            if let Some(pos) = tail.windows(blk.tokens.len()).position(|w| w == blk.tokens.as_slice()) {
                let better = match best {
                    None => true,
                    Some((_, _, best_len)) => blk.tokens.len() > best_len,
                };
                if better {
                    best = Some((pos, key, blk.tokens.len()));
                }
            }
        }
        if let Some((pos, key, _)) = best {
            if let Some(blk) = self.splice_blocks.get_mut(&key) {
                blk.last_used = now;
                return Some((pos, Arc::new(blk.clone())));
            }
        }
        None
    }
}

fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl PromptCache {
    /// Find the longest matching token prefix and deepest restorable checkpoint along it.
    pub fn lookup(&mut self, prompt: &[u32]) -> CacheLookup {
        self.clock += 1;
        let now = self.clock;
        let mut cur_id = 0u64;
        let mut matched = 0usize;
        let mut path = Vec::new();
        let mut best_ckpt_idx: Option<usize> = None;

        loop {
            let children = self.nodes[&cur_id].children.clone();
            let rest = &prompt[matched..];
            if rest.is_empty() {
                break;
            }
            let mut next_match: Option<(u64, usize)> = None;
            for cid in children {
                let child = &self.nodes[&cid];
                if child.tokens.is_empty() {
                    continue;
                }
                if child.tokens[0] == rest[0] {
                    let common = child
                        .tokens
                        .iter()
                        .zip(rest.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    next_match = Some((cid, common));
                    break;
                }
            }
            let Some((cid, common)) = next_match else {
                break;
            };
            let child_len = self.nodes[&cid].tokens.len();
            if let Some(n) = self.nodes.get_mut(&cid) {
                n.last_used = now;
                n.hits += 1;
            }
            matched += common;
            if common < child_len {
                // Partial edge match: cannot use child's endpoint KV/checkpoint directly,
                // stop at `matched` LCP while `best_ckpt_idx` remains at parent.
                break;
            }
            path.push(cid);
            if !matches!(self.nodes[&cid].checkpoint, CkptBacking::None) {
                best_ckpt_idx = Some(path.len() - 1);
            }
            cur_id = cid;
        }

        match best_ckpt_idx {
            Some(idx) => {
                let ckpt_id = path[idx];
                let ckpt_len = self.nodes[&ckpt_id].total_len;
                path.truncate(idx + 1);
                CacheLookup {
                    lcp_len: matched,
                    checkpoint_node_id: Some(ckpt_id),
                    checkpoint_len: ckpt_len,
                    path_node_ids: path,
                }
            }
            None => CacheLookup {
                lcp_len: matched,
                checkpoint_node_id: None,
                checkpoint_len: 0,
                path_node_ids: Vec::new(),
            },
        }
    }

    /// Materialize the checkpoint and KV edges (promoting from NVMe if needed).
    pub fn load_restorable(
        &mut self,
        lookup: &CacheLookup,
        skip_edges_up_to: usize,
    ) -> Result<(Arc<SessionCheckpoint>, Vec<Arc<KvEdgeData>>)> {
        let ckpt_id = lookup
            .checkpoint_node_id
            .ok_or_else(|| anyhow::anyhow!("no checkpoint in lookup"))?;
        let ckpt = self.ensure_ckpt_in_ram(ckpt_id)?;
        let mut edges = Vec::new();
        for &nid in &lookup.path_node_ids {
            let total_len = self.nodes[&nid].total_len;
            if total_len <= skip_edges_up_to {
                continue;
            }
            if let Some(edge) = self.ensure_edge_in_ram(nid)? {
                edges.push(edge);
            }
        }
        self.evict_ram_if_needed(&lookup.path_node_ids);
        Ok((ckpt, edges))
    }

    /// Insert (or update) a prefix node and optionally attach KV edge + checkpoint.
    /// Automatically splits an existing edge if `tokens` diverges mid-edge or lands mid-edge.
    pub fn insert_checkpoint(
        &mut self,
        tokens: &[u32],
        kv_edge: Option<KvEdgeData>,
        checkpoint: Option<SessionCheckpoint>,
    ) -> u64 {
        self.clock += 1;
        let now = self.clock;
        let mut cur_id = 0u64;
        let mut pos = 0usize;

        while pos < tokens.len() {
            let rest = &tokens[pos..];
            let children = self.nodes[&cur_id].children.clone();
            let mut found = None;
            for cid in children {
                let child = &self.nodes[&cid];
                if !child.tokens.is_empty() && child.tokens[0] == rest[0] {
                    let common = child
                        .tokens
                        .iter()
                        .zip(rest.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    found = Some((cid, common, child.tokens.len()));
                    break;
                }
            }
            let Some((cid, common, child_len)) = found else {
                // Create new leaf node under `cur_id`
                let new_id = self.alloc_id();
                self.nodes.insert(
                    new_id,
                    RadixNode {
                        id: new_id,
                        parent: Some(cur_id),
                        tokens: rest.to_vec(),
                        total_len: tokens.len(),
                        children: Vec::new(),
                        kv_edge: EdgeBacking::None,
                        checkpoint: CkptBacking::None,
                        last_used: now,
                        hits: 1,
                    },
                );
                self.nodes.get_mut(&cur_id).unwrap().children.push(new_id);
                cur_id = new_id;
                break;
            };

            if common == child_len {
                if let Some(n) = self.nodes.get_mut(&cid) {
                    n.last_used = now;
                }
                cur_id = cid;
                pos += common;
            } else {
                // Split `cid` at `common`
                cur_id = self.split_edge(cid, common, now);
                pos += common;
            }
        }

        if let Some(edge) = kv_edge {
            self.attach_edge(cur_id, edge);
        }
        if let Some(ckpt) = checkpoint {
            self.attach_ckpt(cur_id, ckpt);
        }
        self.evict_ram_if_needed(&[cur_id]);
        self.evict_disk_if_needed();
        self.flush_index();
        cur_id
    }

    /// Return the `total_len` of the node we would attach to if inserting `tokens`,
    /// i.e. the parent node's `total_len` (useful so caller knows `start_tok` for `export_kv_edge`).
    pub fn find_parent_len_for_insert(&self, tokens: &[u32]) -> usize {
        let mut cur_id = 0u64;
        let mut pos = 0usize;
        while pos < tokens.len() {
            let rest = &tokens[pos..];
            let mut matched = None;
            for &cid in &self.nodes[&cur_id].children {
                let child = &self.nodes[&cid];
                if !child.tokens.is_empty() && child.tokens[0] == rest[0] {
                    let common = child
                        .tokens
                        .iter()
                        .zip(rest.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    matched = Some((cid, common, child.tokens.len()));
                    break;
                }
            }
            let Some((cid, common, child_len)) = matched else {
                break;
            };
            if common < child_len {
                return pos + common;
            }
            cur_id = cid;
            pos += common;
        }
        pos
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn split_edge(&mut self, child_id: u64, split_at: usize, now: u64) -> u64 {
        let mid_id = self.alloc_id();
        let parent_id = self.nodes[&child_id].parent.unwrap();
        let child_tokens = self.nodes[&child_id].tokens.clone();
        let parent_total = self.nodes[&parent_id].total_len;

        // If `child_id` had an edge covering `[parent_total .. child_total]`,
        // splitting it invalidates the single-slice edge on `child_id` unless split;
        // if `child_id` is InRam we can split its `KvEdgeData` cleanly, otherwise drop edge.
        let (mid_edge, rem_edge) = self.split_edge_backing(child_id, split_at);

        let mid_tokens = child_tokens[..split_at].to_vec();
        let rem_tokens = child_tokens[split_at..].to_vec();

        if let Some(p) = self.nodes.get_mut(&parent_id) {
            if let Some(slot) = p.children.iter_mut().find(|&&mut id| id == child_id) {
                *slot = mid_id;
            }
        }
        if let Some(c) = self.nodes.get_mut(&child_id) {
            c.parent = Some(mid_id);
            c.tokens = rem_tokens;
            c.kv_edge = rem_edge;
        }
        self.nodes.insert(
            mid_id,
            RadixNode {
                id: mid_id,
                parent: Some(parent_id),
                tokens: mid_tokens,
                total_len: parent_total + split_at,
                children: vec![child_id],
                kv_edge: mid_edge,
                checkpoint: CkptBacking::None,
                last_used: now,
                hits: 1,
            },
        );
        mid_id
    }

    fn split_edge_backing(&mut self, node_id: u64, split_at: usize) -> (EdgeBacking, EdgeBacking) {
        let old = std::mem::replace(&mut self.nodes.get_mut(&node_id).unwrap().kv_edge, EdgeBacking::None);
        match old {
            EdgeBacking::None => (EdgeBacking::None, EdgeBacking::None),
            EdgeBacking::InRam { data, bytes, .. } => {
                self.ram_used = self.ram_used.saturating_sub(bytes);
                let (left, right) = slice_kv_edge(&data, split_at);
                let lb = left.byte_size();
                let rb = right.byte_size();
                let l_arc = Arc::new(left);
                let r_arc = Arc::new(right);
                self.ram_used += lb + rb;
                self.schedule_edge_write(node_id, r_arc.clone());
                (
                    EdgeBacking::InRam {
                        data: l_arc,
                        bytes: lb,
                        persisted: false,
                    },
                    EdgeBacking::InRam {
                        data: r_arc,
                        bytes: rb,
                        persisted: false,
                    },
                )
            }
            EdgeBacking::OnDisk { path, bytes } => {
                // Keep disk clean: load & split if small, or drop and let next hit re-populate.
                if let Ok(raw) = fs::read(&path) {
                    if let Ok(data) = KvEdgeData::from_bytes(&raw) {
                        self.disk_used = self.disk_used.saturating_sub(bytes as u64);
                        if let Some(ref tx) = self.disk_tx {
                            let _ = tx.send(DiskCmd::RemoveFile(path));
                        }
                        let (left, right) = slice_kv_edge(&data, split_at);
                        let lb = left.byte_size();
                        let rb = right.byte_size();
                        let l_arc = Arc::new(left);
                        let r_arc = Arc::new(right);
                        self.ram_used += lb + rb;
                        self.schedule_edge_write(node_id, r_arc.clone());
                        return (
                            EdgeBacking::InRam {
                                data: l_arc,
                                bytes: lb,
                                persisted: false,
                            },
                            EdgeBacking::InRam {
                                data: r_arc,
                                bytes: rb,
                                persisted: false,
                            },
                        );
                    }
                }
                (EdgeBacking::None, EdgeBacking::None)
            }
        }
    }

    fn attach_edge(&mut self, node_id: u64, edge: KvEdgeData) {
        let bytes = edge.byte_size();
        let old_ram = match &self.nodes[&node_id].kv_edge {
            EdgeBacking::InRam { bytes, .. } => *bytes,
            _ => 0,
        };
        self.ram_used = self.ram_used.saturating_sub(old_ram) + bytes;
        let arc = Arc::new(edge);
        self.schedule_edge_write(node_id, arc.clone());
        self.nodes.get_mut(&node_id).unwrap().kv_edge = EdgeBacking::InRam {
            data: arc,
            bytes,
            persisted: true,
        };
    }

    fn attach_ckpt(&mut self, node_id: u64, ckpt: SessionCheckpoint) {
        let bytes = ckpt.byte_size();
        let old_ram = match &self.nodes[&node_id].checkpoint {
            CkptBacking::InRam { bytes, .. } => *bytes,
            _ => 0,
        };
        self.ram_used = self.ram_used.saturating_sub(old_ram) + bytes;
        let arc = Arc::new(ckpt);
        self.schedule_ckpt_write(node_id, arc.clone());
        self.nodes.get_mut(&node_id).unwrap().checkpoint = CkptBacking::InRam {
            data: arc,
            bytes,
            persisted: true,
        };
    }

    fn edge_path(&self, node_id: u64) -> PathBuf {
        self.cache_dir.join(format!("{node_id}.edge"))
    }

    fn ckpt_path(&self, node_id: u64) -> PathBuf {
        self.cache_dir.join(format!("{node_id}.ckpt"))
    }

    fn schedule_edge_write(&mut self, _node_id: u64, data: Arc<KvEdgeData>) {
        if self.disk_budget == 0 {
            return;
        }
        let path = self.edge_path(_node_id);
        let bytes = data.byte_size() as u64;
        self.disk_used += bytes;
        if let Some(ref tx) = self.disk_tx {
            let _ = tx.send(DiskCmd::WriteEdge { path, data });
        }
    }

    fn schedule_ckpt_write(&mut self, node_id: u64, data: Arc<SessionCheckpoint>) {
        if self.disk_budget == 0 {
            return;
        }
        let path = self.ckpt_path(node_id);
        let bytes = data.byte_size() as u64;
        self.disk_used += bytes;
        if let Some(ref tx) = self.disk_tx {
            let _ = tx.send(DiskCmd::WriteCkpt { path, data });
        }
    }

    fn ensure_edge_in_ram(&mut self, node_id: u64) -> Result<Option<Arc<KvEdgeData>>> {
        let now = self.clock;
        match self.nodes.get(&node_id).map(|n| &n.kv_edge) {
            None | Some(EdgeBacking::None) => Ok(None),
            Some(EdgeBacking::InRam { data, .. }) => Ok(Some(data.clone())),
            Some(EdgeBacking::OnDisk { path, .. }) => {
                let raw = fs::read(path).with_context(|| format!("read edge {}", path.display()))?;
                let data = Arc::new(KvEdgeData::from_bytes(&raw)?);
                let bytes = data.byte_size();
                self.ram_used += bytes;
                let n = self.nodes.get_mut(&node_id).unwrap();
                n.last_used = now;
                n.kv_edge = EdgeBacking::InRam {
                    data: data.clone(),
                    bytes,
                    persisted: true,
                };
                Ok(Some(data))
            }
        }
    }

    fn ensure_ckpt_in_ram(&mut self, node_id: u64) -> Result<Arc<SessionCheckpoint>> {
        let now = self.clock;
        match self.nodes.get(&node_id).map(|n| &n.checkpoint) {
            Some(CkptBacking::InRam { data, .. }) => Ok(data.clone()),
            Some(CkptBacking::OnDisk { path, .. }) => {
                let raw = fs::read(path).with_context(|| format!("read ckpt {}", path.display()))?;
                let data = Arc::new(SessionCheckpoint::from_bytes(&raw)?);
                let bytes = data.byte_size();
                self.ram_used += bytes;
                let n = self.nodes.get_mut(&node_id).unwrap();
                n.last_used = now;
                n.checkpoint = CkptBacking::InRam {
                    data: data.clone(),
                    bytes,
                    persisted: true,
                };
                Ok(data)
            }
            _ => anyhow::bail!("checkpoint missing on node {node_id}"),
        }
    }

    fn evict_ram_if_needed(&mut self, pinned: &[u64]) {
        while self.ram_used > self.ram_budget {
            let mut candidate: Option<(u64, u64)> = None;
            for (&nid, n) in &self.nodes {
                if nid == 0 || pinned.contains(&nid) {
                    continue;
                }
                let has_ram = matches!(n.kv_edge, EdgeBacking::InRam { .. })
                    || matches!(n.checkpoint, CkptBacking::InRam { .. });
                if !has_ram {
                    continue;
                }
                if candidate.is_none_or(|(_, lu)| n.last_used < lu) {
                    candidate = Some((nid, n.last_used));
                }
            }
            let Some((nid, _)) = candidate else {
                break;
            };
            let ep = self.edge_path(nid);
            let cp = self.ckpt_path(nid);
            let n = self.nodes.get_mut(&nid).unwrap();
            if let EdgeBacking::InRam { bytes, .. } = &n.kv_edge {
                let b = *bytes;
                self.ram_used = self.ram_used.saturating_sub(b);
                n.kv_edge = if self.disk_budget > 0 {
                    EdgeBacking::OnDisk { path: ep, bytes: b }
                } else {
                    EdgeBacking::None
                };
            }
            if let CkptBacking::InRam { bytes, .. } = &n.checkpoint {
                let b = *bytes;
                self.ram_used = self.ram_used.saturating_sub(b);
                n.checkpoint = if self.disk_budget > 0 {
                    CkptBacking::OnDisk { path: cp, bytes: b }
                } else {
                    CkptBacking::None
                };
            }
        }
    }

    fn evict_disk_if_needed(&mut self) {
        if self.disk_budget == 0 {
            return;
        }
        while self.disk_used > self.disk_budget {
            let mut candidate: Option<(u64, u64)> = None;
            for (&nid, n) in &self.nodes {
                if nid == 0 || !n.children.is_empty() {
                    continue;
                }
                if candidate.is_none_or(|(_, lu)| n.last_used < lu) {
                    candidate = Some((nid, n.last_used));
                }
            }
            let Some((nid, _)) = candidate else {
                break;
            };
            if let Some(n) = self.nodes.remove(&nid) {
                if let Some(pid) = n.parent {
                    if let Some(p) = self.nodes.get_mut(&pid) {
                        p.children.retain(|&c| c != nid);
                    }
                }
                match n.kv_edge {
                    EdgeBacking::InRam { bytes, persisted, .. } => {
                        self.ram_used = self.ram_used.saturating_sub(bytes);
                        if persisted {
                            self.disk_used = self.disk_used.saturating_sub(bytes as u64);
                            if let Some(ref tx) = self.disk_tx {
                                let _ = tx.send(DiskCmd::RemoveFile(self.edge_path(nid)));
                            }
                        }
                    }
                    EdgeBacking::OnDisk { path, bytes } => {
                        self.disk_used = self.disk_used.saturating_sub(bytes as u64);
                        if let Some(ref tx) = self.disk_tx {
                            let _ = tx.send(DiskCmd::RemoveFile(path));
                        }
                    }
                    EdgeBacking::None => {}
                }
                match n.checkpoint {
                    CkptBacking::InRam { bytes, persisted, .. } => {
                        self.ram_used = self.ram_used.saturating_sub(bytes);
                        if persisted {
                            self.disk_used = self.disk_used.saturating_sub(bytes as u64);
                            if let Some(ref tx) = self.disk_tx {
                                let _ = tx.send(DiskCmd::RemoveFile(self.ckpt_path(nid)));
                            }
                        }
                    }
                    CkptBacking::OnDisk { path, bytes } => {
                        self.disk_used = self.disk_used.saturating_sub(bytes as u64);
                        if let Some(ref tx) = self.disk_tx {
                            let _ = tx.send(DiskCmd::RemoveFile(path));
                        }
                    }
                    CkptBacking::None => {}
                }
            }
        }
    }

    fn flush_index(&self) {
        if self.disk_budget == 0 {
            return;
        }
        let mut persisted_nodes = Vec::with_capacity(self.nodes.len());
        for n in self.nodes.values() {
            let (edge_file, edge_bytes) = match &n.kv_edge {
                EdgeBacking::InRam { bytes, .. } => (Some(format!("{}.edge", n.id)), *bytes),
                EdgeBacking::OnDisk { bytes, .. } => (Some(format!("{}.edge", n.id)), *bytes),
                EdgeBacking::None => (None, 0),
            };
            let (ckpt_file, ckpt_bytes) = match &n.checkpoint {
                CkptBacking::InRam { bytes, .. } => (Some(format!("{}.ckpt", n.id)), *bytes),
                CkptBacking::OnDisk { bytes, .. } => (Some(format!("{}.ckpt", n.id)), *bytes),
                CkptBacking::None => (None, 0),
            };
            persisted_nodes.push(PersistedNode {
                id: n.id,
                parent: n.parent,
                tokens: n.tokens.clone(),
                total_len: n.total_len,
                children: n.children.clone(),
                edge_file,
                edge_bytes,
                ckpt_file,
                ckpt_bytes,
                last_used: n.last_used,
                hits: n.hits,
            });
        }
        let idx = PersistedIndex {
            version: 1,
            next_id: self.next_id,
            clock: self.clock,
            nodes: persisted_nodes,
        };
        if let Ok(bytes) = serde_json::to_vec(&idx) {
            let path = self.cache_dir.join("index.json");
            if let Some(ref tx) = self.disk_tx {
                let _ = tx.send(DiskCmd::WriteIndex { path, bytes });
            }
        }
    }

    fn load_index(&mut self) {
        let idx_path = self.cache_dir.join("index.json");
        let Ok(raw) = fs::read(&idx_path) else {
            return;
        };
        let Ok(idx) = serde_json::from_slice::<PersistedIndex>(&raw) else {
            return;
        };
        if idx.version != 1 {
            return;
        }
        self.next_id = idx.next_id.max(1);
        self.clock = idx.clock.max(1);
        self.nodes.clear();
        self.disk_used = 0;
        for pn in idx.nodes {
            let kv_edge = match pn.edge_file {
                Some(f) if self.cache_dir.join(&f).is_file() => {
                    self.disk_used += pn.edge_bytes as u64;
                    EdgeBacking::OnDisk {
                        path: self.cache_dir.join(f),
                        bytes: pn.edge_bytes,
                    }
                }
                _ => EdgeBacking::None,
            };
            let checkpoint = match pn.ckpt_file {
                Some(f) if self.cache_dir.join(&f).is_file() => {
                    self.disk_used += pn.ckpt_bytes as u64;
                    CkptBacking::OnDisk {
                        path: self.cache_dir.join(f),
                        bytes: pn.ckpt_bytes,
                    }
                }
                _ => CkptBacking::None,
            };
            self.nodes.insert(
                pn.id,
                RadixNode {
                    id: pn.id,
                    parent: pn.parent,
                    tokens: pn.tokens,
                    total_len: pn.total_len,
                    children: pn.children,
                    kv_edge,
                    checkpoint,
                    last_used: pn.last_used,
                    hits: pn.hits,
                },
            );
        }
        if !self.nodes.contains_key(&0) {
            self.nodes.clear();
            self.nodes.insert(
                0,
                RadixNode {
                    id: 0,
                    parent: None,
                    tokens: Vec::new(),
                    total_len: 0,
                    children: Vec::new(),
                    kv_edge: EdgeBacking::None,
                    checkpoint: CkptBacking::None,
                    last_used: 0,
                    hits: 0,
                },
            );
        }
    }
}

fn slice_kv_edge(edge: &KvEdgeData, split_at: usize) -> (KvEdgeData, KvEdgeData) {
    let left_len = split_at.min(edge.len_tok);
    let right_len = edge.len_tok.saturating_sub(left_len);
    let mut left_layers = Vec::with_capacity(edge.layers.len());
    let mut right_layers = Vec::with_capacity(edge.layers.len());
    for l in &edge.layers {
        let mut l_data = Vec::with_capacity(l.n_kv * 2 * left_len * l.row_u32);
        let mut r_data = Vec::with_capacity(l.n_kv * 2 * right_len * l.row_u32);
        let head_stride = edge.len_tok * l.row_u32;
        for plane_h in 0..(l.n_kv * 2) {
            let base = plane_h * head_stride;
            let mid = base + left_len * l.row_u32;
            let end = base + edge.len_tok * l.row_u32;
            l_data.extend_from_slice(&l.kv_data[base..mid]);
            r_data.extend_from_slice(&l.kv_data[mid..end]);
        }
        left_layers.push(flashmoe_core::prompt_state::AttnKvLayerSlice {
            kv_slot: l.kv_slot,
            n_kv: l.n_kv,
            row_u32: l.row_u32,
            kv_data: l_data,
        });
        right_layers.push(flashmoe_core::prompt_state::AttnKvLayerSlice {
            kv_slot: l.kv_slot,
            n_kv: l.n_kv,
            row_u32: l.row_u32,
            kv_data: r_data,
        });
    }
    let (left_e3, right_e3) = match &edge.eagle3 {
        Some(e) => {
            let mut l_data = Vec::with_capacity(e.n_kv * 2 * left_len * e.row_u32);
            let mut r_data = Vec::with_capacity(e.n_kv * 2 * right_len * e.row_u32);
            let head_stride = edge.len_tok * e.row_u32;
            for plane_h in 0..(e.n_kv * 2) {
                let base = plane_h * head_stride;
                let mid = base + left_len * e.row_u32;
                let end = base + edge.len_tok * e.row_u32;
                l_data.extend_from_slice(&e.kv_data[base..mid]);
                r_data.extend_from_slice(&e.kv_data[mid..end]);
            }
            (
                Some(flashmoe_core::prompt_state::Eagle3KvSlice {
                    n_kv: e.n_kv,
                    row_u32: e.row_u32,
                    kv_data: l_data,
                }),
                Some(flashmoe_core::prompt_state::Eagle3KvSlice {
                    n_kv: e.n_kv,
                    row_u32: e.row_u32,
                    kv_data: r_data,
                }),
            )
        }
        None => (None, None),
    };
    (
        KvEdgeData {
            start_tok: edge.start_tok,
            len_tok: left_len,
            layers: left_layers,
            eagle3: left_e3,
        },
        KvEdgeData {
            start_tok: edge.start_tok + left_len,
            len_tok: right_len,
            layers: right_layers,
            eagle3: right_e3,
        },
    )
}

pub fn default_cache_root() -> PathBuf {
    if let Ok(dir) = std::env::var("FLASHMOE_CACHE_DIR") {
        return PathBuf::from(dir);
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        return PathBuf::from(xdg).join("flashmoe/prompt-cache");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".cache/flashmoe/prompt-cache");
    }
    PathBuf::from(".flashmoe-prompt-cache")
}

fn sanitize_key(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flashmoe_core::prompt_state::{AttnKvLayerSlice, GdnLayerSnapshot};

    fn dummy_edge(start: usize, len: usize) -> KvEdgeData {
        KvEdgeData {
            start_tok: start,
            len_tok: len,
            layers: vec![AttnKvLayerSlice {
                kv_slot: 0,
                n_kv: 2,
                row_u32: 4,
                kv_data: vec![start as u32 + 1; 2 * 2 * len * 4],
            }],
            eagle3: None,
        }
    }

    fn dummy_ckpt(pos: usize, payload_bytes: usize) -> SessionCheckpoint {
        SessionCheckpoint {
            pos,
            gdn_layers: vec![GdnLayerSnapshot {
                il: 0,
                gpu_slot: 0,
                conv_parity: 0,
                data: vec![7u8; payload_bytes],
            }],
            last_hidden: vec![0.5; 16],
            eagle_kv_start: 0,
            eagle_pending_pos0: pos,
            eagle_pending_e_aux: Vec::new(),
            eagle_last_aux: vec![0.1; 48],
        }
    }

    #[test]
    fn radix_split_branch_and_disk_reload() {
        let dir = std::env::temp_dir().join(format!("fm_pc_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        {
            let mut cache = PromptCache::open("test-model", Some(dir.clone()), 1024 * 1024, 16 * 1024 * 1024).unwrap();
            let p1: Vec<u32> = (1..=10).collect();
            cache.insert_checkpoint(&p1, Some(dummy_edge(0, 10)), Some(dummy_ckpt(10, 256)));

            // Branch at token 6 (common prefix 1..=6)
            let p2: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 99, 100];
            let lk = cache.lookup(&p2);
            assert_eq!(lk.lcp_len, 6);
            assert!(lk.checkpoint_node_id.is_none());

            // Insert branch checkpoint at 6 and 8
            cache.insert_checkpoint(&p2[..6], Some(dummy_edge(0, 6)), Some(dummy_ckpt(6, 256)));
            cache.insert_checkpoint(&p2, Some(dummy_edge(6, 2)), Some(dummy_ckpt(8, 256)));

            let lk2 = cache.lookup(&[1, 2, 3, 4, 5, 6, 77]);
            assert_eq!(lk2.lcp_len, 6);
            assert_eq!(lk2.checkpoint_len, 6);
            let (ckpt, edges) = cache.load_restorable(&lk2, 0).unwrap();
            assert_eq!(ckpt.pos, 6);
            assert_eq!(edges.len(), 1);
            assert_eq!(edges[0].len_tok, 6);
        }
        // Reopen from NVMe index
        {
            let mut cache = PromptCache::open("test-model", Some(dir.clone()), 1024 * 1024, 16 * 1024 * 1024).unwrap();
            let lk = cache.lookup(&[1, 2, 3, 4, 5, 6, 99, 100]);
            assert_eq!(lk.lcp_len, 8);
            assert_eq!(lk.checkpoint_len, 8);
            let (ckpt, edges) = cache.load_restorable(&lk, 0).unwrap();
            assert_eq!(ckpt.pos, 8);
            assert_eq!(edges.iter().map(|e| e.len_tok).sum::<usize>(), 8);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ram_eviction_spills_to_disk() {
        let dir = std::env::temp_dir().join(format!("fm_pc_evict_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut cache = PromptCache::open("evict-model", Some(dir.clone()), 2500, 10 * 1024 * 1024).unwrap();
        cache.insert_checkpoint(&[1, 2, 3], Some(dummy_edge(0, 3)), Some(dummy_ckpt(3, 1500)));
        cache.insert_checkpoint(&[4, 5, 6], Some(dummy_edge(0, 3)), Some(dummy_ckpt(3, 1500)));
        assert!(cache.ram_used() <= 2500);
        // Wait briefly for IO thread flush by dropping & reopening or checking lookup
        drop(cache);
        let mut reopened = PromptCache::open("evict-model", Some(dir.clone()), 2000, 10 * 1024 * 1024).unwrap();
        let lk = reopened.lookup(&[1, 2, 3]);
        assert_eq!(lk.checkpoint_len, 3);
        let (ckpt, _) = reopened.load_restorable(&lk, 0).unwrap();
        assert_eq!(ckpt.pos, 3);
        let _ = fs::remove_dir_all(&dir);
    }
}
