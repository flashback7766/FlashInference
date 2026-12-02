//! Byte-level BPE tokenizer for the qwen35 vocabulary.
//!
//! The vocabulary is stored in GGUF exactly as the original tokenizer.json:
//! tokens are byte-encoded with the GPT-2 byte-to-unicode table, and the
//! pre-tokenizer is Qwen's split regex.  We port llama.cpp's hand-written
//! splitter instead of using a regex crate: the original regex contains a
//! lookahead (`\s+(?!\S)`) which Rust's regex engine does not support.

use crate::gguf::{GgufFile, Value};
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use unicode_properties::general_category::{GeneralCategory, UnicodeGeneralCategory};

#[derive(Debug, Clone, Copy, Default)]
struct Flags {
    letter: bool,
    mark: bool,
    number: bool,
    whitespace: bool,
}

fn unicode_flags(c: char) -> Flags {
    use GeneralCategory::*;
    let gc = c.general_category();
    Flags {
        letter: matches!(
            gc,
            UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter
        ),
        mark: matches!(gc, NonspacingMark | SpacingMark | EnclosingMark),
        number: matches!(gc, DecimalNumber | LetterNumber | OtherNumber),
        whitespace: c.is_whitespace(),
    }
}

fn byte_to_unicode() -> [char; 256] {
    let mut visible = [false; 256];
    for b in b'!'..=b'~' {
        visible[b as usize] = true;
    }
    for b in 0xA1..=0xAC {
        visible[b as usize] = true;
    }
    for b in 0xAE..=0xFF {
        visible[b as usize] = true;
    }
    let mut map = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..256usize {
        let cp = if visible[b] {
            b as u32
        } else {
            let cp = next;
            next += 1;
            cp
        };
        map[b] = char::from_u32(cp).expect("byte alphabet is valid unicode");
    }
    map
}

/// A conversation message in the OpenAI shape the UI sends.
#[derive(Debug, Clone, Default)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone, Default)]
pub struct ToolCall {
    pub name: String,
    /// Arguments in insertion order. Values are already JSON-encoded when they
    /// are not strings (the chat template uses `tojson` on those).
    pub arguments: Vec<(String, String)>,
}

pub struct Tokenizer {
    token_bytes: Vec<Vec<u8>>,
    token_text: Vec<String>,
    id_by_text: HashMap<String, u32>,
    token_type: Vec<u8>,
    merge_rank: HashMap<String, u32>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    specials: Vec<(String, u32)>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub vocab_size: usize,
}

impl Tokenizer {
    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        let tokens = match file.get("tokenizer.ggml.tokens") {
            Some(Value::Array(items)) => items,
            _ => bail!("tokenizer.ggml.tokens missing"),
        };
        let model = file.get_str("tokenizer.ggml.model").unwrap_or("gpt2");
        if model != "gpt2" {
            bail!("unsupported tokenizer model: {model}");
        }

        let mut token_bytes = Vec::with_capacity(tokens.len());
        let mut token_text = Vec::with_capacity(tokens.len());
        let mut id_by_text = HashMap::with_capacity(tokens.len());
        for (id, item) in tokens.iter().enumerate() {
            let Value::String(bytes) = item else {
                bail!("token {id} is not a string");
            };
            let text = std::str::from_utf8(bytes)
                .with_context(|| format!("token {id} is not valid UTF-8"))?
                .to_owned();
            id_by_text.insert(text.clone(), id as u32);
            token_bytes.push(bytes.clone());
            token_text.push(text);
        }

        let token_type = match file.get("tokenizer.ggml.token_type") {
            Some(Value::Array(items)) => items
                .iter()
                .map(|v| v.as_u64().unwrap_or(1) as u8)
                .collect::<Vec<_>>(),
            _ => vec![1; tokens.len()],
        };

        let mut merge_rank = HashMap::new();
        if let Some(Value::Array(merges)) = file.get("tokenizer.ggml.merges") {
            for (rank, item) in merges.iter().enumerate() {
                let Value::String(bytes) = item else { continue };
                let Ok(text) = std::str::from_utf8(bytes) else {
                    continue;
                };
                merge_rank.entry(text.to_owned()).or_insert(rank as u32);
            }
        }

        let byte_to_char = byte_to_unicode();
        let mut char_to_byte = HashMap::with_capacity(256);
        for (b, &c) in byte_to_char.iter().enumerate() {
            char_to_byte.insert(c, b as u8);
        }

        let mut specials = Vec::new();
        for (id, text) in token_text.iter().enumerate() {
            let ty = token_type.get(id).copied().unwrap_or(1);
            if ty == 3 || ty == 4 || ty == 2 {
                specials.push((text.clone(), id as u32));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let get_id = |key: &str| file.get_u64(key).map(|v| v as u32);
        let vocab_size = token_text.len();
        Ok(Self {
            token_bytes,
            token_text,
            id_by_text,
            token_type,
            merge_rank,
            byte_to_char,
            char_to_byte,
            specials,
            bos: get_id("tokenizer.ggml.bos_token_id"),
            eos: get_id("tokenizer.ggml.eos_token_id"),
            vocab_size,
        })
    }

    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.token_text.get(id as usize).map(String::as_str)
    }

    pub fn is_special(&self, id: u32) -> bool {
        matches!(self.token_type.get(id as usize).copied(), Some(2 | 3 | 4))
    }

    pub fn is_eog(&self, id: u32) -> bool {
        self.eos == Some(id)
    }

    fn encode_word(&self, encoded: &str) -> Vec<u32> {
        let mut symbols: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                let mut key = String::with_capacity(symbols[i].len() + symbols[i + 1].len() + 1);
                key.push_str(&symbols[i]);
                key.push(' ');
                key.push_str(&symbols[i + 1]);
                if let Some(&rank) = self.merge_rank.get(&key) {
                    if best.is_none_or(|(_, br)| rank < br) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((i, _)) = best else { break };
            let right = symbols.remove(i + 1);
            symbols[i].push_str(&right);
        }

        let mut out = Vec::with_capacity(symbols.len());
        for symbol in &symbols {
            if let Some(&id) = self.id_by_text.get(symbol) {
                out.push(id);
            } else {
                // Fall back to one token per byte-encoded character. This is
                // what llama.cpp does when a merge result is not in the vocab.
                for c in symbol.chars() {
                    let s = c.to_string();
                    if let Some(&id) = self.id_by_text.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
        out
    }

    fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let cpts: Vec<char> = text.chars().collect();
        if cpts.is_empty() {
            return Vec::new();
        }
        let flags: Vec<Flags> = cpts.iter().map(|&c| unicode_flags(c)).collect();
        let n = cpts.len();
        let flag_at = |i: usize| flags.get(i).copied().unwrap_or_default();

        let mut out = Vec::new();
        let mut previous_end = 0usize;
        let mut pos = 0usize;
        while pos < n {
            let cpt = cpts[pos];
            let fl = flags[pos];

            // (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if cpt == '\'' && pos + 1 < n {
                let c1 = cpts[pos + 1].to_ascii_lowercase();
                if matches!(c1, 's' | 't' | 'm' | 'd') {
                    let end = pos + 2;
                    self.push_word(&cpts, previous_end, end, &mut out);
                    previous_end = end;
                    pos = end;
                    continue;
                }
                if pos + 2 < n {
                    let c2 = cpts[pos + 2].to_ascii_lowercase();
                    if (c1 == 'r' && c2 == 'e')
                        || (c1 == 'v' && c2 == 'e')
                        || (c1 == 'l' && c2 == 'l')
                    {
                        let end = pos + 3;
                        self.push_word(&cpts, previous_end, end, &mut out);
                        previous_end = end;
                        pos = end;
                        continue;
                    }
                }
            }

            // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if cpt != '\r' && cpt != '\n' && !fl.number {
                let next = flag_at(pos + 1);
                if fl.letter || fl.mark || next.letter || next.mark {
                    pos += 1;
                    while pos < n && (flags[pos].letter || flags[pos].mark) {
                        pos += 1;
                    }
                    self.push_word(&cpts, previous_end, pos, &mut out);
                    previous_end = pos;
                    continue;
                }
            }

            // \p{N}
            if fl.number {
                pos += 1;
                self.push_word(&cpts, previous_end, pos, &mut out);
                previous_end = pos;
                continue;
            }

            //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            let (f2, exists) = if cpt == ' ' {
                (flag_at(pos + 1), pos + 1 < n)
            } else {
                (fl, true)
            };
            if exists && !(f2.whitespace || f2.letter || f2.mark || f2.number) {
                if cpt == ' ' {
                    pos += 1;
                }
                loop {
                    if pos >= n {
                        break;
                    }
                    let f = flags[pos];
                    if f.whitespace || f.letter || f.mark || f.number {
                        break;
                    }
                    pos += 1;
                }
                while pos < n && (cpts[pos] == '\r' || cpts[pos] == '\n') {
                    pos += 1;
                }
                self.push_word(&cpts, previous_end, pos, &mut out);
                previous_end = pos;
                continue;
            }

            let mut num_ws = 0usize;
            let mut last_end_r_or_n = 0usize;
            while pos + num_ws < n && flags[pos + num_ws].whitespace {
                let c = cpts[pos + num_ws];
                if c == '\r' || c == '\n' {
                    last_end_r_or_n = pos + num_ws + 1;
                }
                num_ws += 1;
            }

            // \s*[\r\n]+
            if last_end_r_or_n > 0 {
                pos = last_end_r_or_n;
                self.push_word(&cpts, previous_end, pos, &mut out);
                previous_end = pos;
                continue;
            }
            // \s+(?!\S)
            if num_ws > 1 && pos + num_ws < n {
                pos += num_ws - 1;
                self.push_word(&cpts, previous_end, pos, &mut out);
                previous_end = pos;
                continue;
            }
            // \s+
            if num_ws > 0 {
                pos += num_ws;
                self.push_word(&cpts, previous_end, pos, &mut out);
                previous_end = pos;
                continue;
            }

            pos += 1;
            self.push_word(&cpts, previous_end, pos, &mut out);
            previous_end = pos;
        }
        out
    }

    fn push_word(&self, cpts: &[char], start: usize, end: usize, out: &mut Vec<u32>) {
        if start >= end {
            return;
        }
        let mut encoded = String::with_capacity((end - start) * 2);
        for &c in &cpts[start..end] {
            let mut buf = [0u8; 4];
            for &b in c.encode_utf8(&mut buf).as_bytes() {
                encoded.push(self.byte_to_char[b as usize]);
            }
        }
        out.extend(self.encode_word(&encoded));
    }

    /// Plain text encoding. Special tokens that happen to appear in the text
    /// are treated as ordinary text.
    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        self.encode_ordinary(text)
    }

    /// Encode text, recognizing special tokens such as `<|im_start|>`.
    /// This matches llama.cpp's `parse_special = true` mode.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'<' {
                let rest = &text[i..];
                if let Some((token, id)) = self
                    .specials
                    .iter()
                    .find(|(token, _)| rest.starts_with(token.as_str()))
                {
                    if start < i {
                        out.extend(self.encode_ordinary(&text[start..i]));
                    }
                    out.push(*id);
                    i += token.len();
                    start = i;
                    continue;
                }
            }
            i += text[i..]
                .chars()
                .next()
                .map(char::len_utf8)
                .unwrap_or(1);
        }
        if start < text.len() {
            out.extend(self.encode_ordinary(&text[start..]));
        }
        out
    }

    fn piece_to_bytes(&self, id: u32) -> Vec<u8> {
        let Some(token) = self.token_bytes.get(id as usize) else {
            return Vec::new();
        };
        let ty = self.token_type.get(id as usize).copied().unwrap_or(1);
        if ty == 6 && token.len() == 6 && token.starts_with(b"<0x") && token.ends_with(b">") {
            if let Ok(hex) = std::str::from_utf8(&token[3..5]) {
                if let Ok(byte) = u8::from_str_radix(hex, 16) {
                    return vec![byte];
                }
            }
        }
        let Ok(text) = std::str::from_utf8(token) else {
            return token.clone();
        };
        let mut out = Vec::with_capacity(text.len());
        for c in text.chars() {
            if let Some(&b) = self.char_to_byte.get(&c) {
                out.push(b);
            } else {
                out.extend(c.to_string().as_bytes());
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.decode_skip(ids, true)
    }

    pub fn decode_skip(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if skip_special && self.is_special(id) {
                continue;
            }
            bytes.extend(self.piece_to_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode a single token as raw bytes, used by the incremental streamer to
    /// hold back incomplete UTF-8 sequences.  Chat control tokens (`<|...|>`)
    /// are suppressed; user-facing special tags such as `<tool_call>` are kept
    /// so the agent loop can parse them from the stream.
    pub fn token_piece(&self, id: u32) -> Option<Vec<u8>> {
        if self.is_special(id) {
            let text = self.token_text(id)?;
            if text.starts_with("<|") {
                return None;
            }
            return Some(text.as_bytes().to_vec());
        }
        Some(self.piece_to_bytes(id))
    }

    /// Render a chat conversation with Qwen's template. Tools are JSON
    /// documents, already serialized (the template inserts them with tojson).
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[String],
        enable_thinking: bool,
        preserve_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<String> {
        let (out, _) = self.render_chat_with_boundaries(
            messages,
            tools,
            enable_thinking,
            preserve_thinking,
            add_generation_prompt,
        )?;
        Ok(out)
    }

    fn render_chat_with_boundaries(
        &self,
        messages: &[ChatMessage],
        tools: &[String],
        enable_thinking: bool,
        preserve_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<(String, Vec<usize>)> {
        if messages.is_empty() {
            bail!("no messages provided");
        }
        let mut out = String::new();
        let mut byte_boundaries = Vec::new();
        let first_is_system = messages[0].role == "system";

        if !tools.is_empty() {
            out.push_str("<|im_start|>system\n");
            out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for tool in tools {
                out.push('\n');
                out.push_str(tool);
            }
            out.push_str("\n</tools>");
            out.push_str("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
            if first_is_system {
                let content = messages[0].content.trim();
                if !content.is_empty() {
                    out.push_str("\n\n");
                    out.push_str(content);
                }
            }
            out.push_str("<|im_end|>\n");
            byte_boundaries.push(out.len());
        } else if first_is_system {
            out.push_str("<|im_start|>system\n");
            out.push_str(messages[0].content.trim());
            out.push_str("<|im_end|>\n");
            byte_boundaries.push(out.len());
        }

        // Last user query that is not a tool response.
        let mut last_query_index = messages.len() - 1;
        let mut found_query = false;
        for (i, message) in messages.iter().enumerate().rev() {
            if message.role != "user" {
                continue;
            }
            let content = message.content.trim();
            let is_tool_response =
                content.starts_with("<tool_response>") && content.ends_with("</tool_response>");
            if !is_tool_response {
                last_query_index = i;
                found_query = true;
                break;
            }
        }
        if !found_query {
            bail!("no user query found in messages");
        }

        let last = messages.len() - 1;
        for (i, message) in messages.iter().enumerate() {
            let content = message.content.trim();
            match message.role.as_str() {
                "system" => {
                    if i != 0 {
                        bail!("system message must be at the beginning");
                    }
                }
                "user" => {
                    out.push_str("<|im_start|>user\n");
                    out.push_str(content);
                    out.push_str("<|im_end|>\n");
                    byte_boundaries.push(out.len());
                }
                "assistant" => {
                    let mut content = content.to_owned();
                    let mut reasoning = message.reasoning_content.clone().unwrap_or_default();
                    if message.reasoning_content.is_none() {
                        if let Some(idx) = content.find("</think>") {
                            let before = content[..idx].trim_end_matches('\n');
                            reasoning = before
                                .rsplit("<think>")
                                .next()
                                .unwrap_or("")
                                .trim_start_matches('\n')
                                .to_owned();
                            content = content[idx + "</think>".len()..]
                                .trim_start_matches('\n')
                                .to_owned();
                        }
                    }
                    let reasoning = reasoning.trim();
                    out.push_str("<|im_start|>assistant\n");
                    if preserve_thinking || i > last_query_index {
                        out.push_str("<think>\n");
                        out.push_str(reasoning);
                        out.push_str("\n</think>\n\n");
                    }
                    out.push_str(&content);
                    for (call_index, call) in message.tool_calls.iter().enumerate() {
                        if call_index == 0 {
                            if content.trim().is_empty() {
                                out.push_str("<tool_call>\n<function=");
                            } else {
                                out.push_str("\n\n<tool_call>\n<function=");
                            }
                        } else {
                            out.push_str("\n<tool_call>\n<function=");
                        }
                        out.push_str(&call.name);
                        out.push_str(">\n");
                        for (name, value) in &call.arguments {
                            out.push_str("<parameter=");
                            out.push_str(name);
                            out.push_str(">\n");
                            out.push_str(value);
                            out.push_str("\n</parameter>\n");
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                    out.push_str("<|im_end|>\n");
                    byte_boundaries.push(out.len());
                }
                "tool" => {
                    let previous_is_tool = i > 0 && messages[i - 1].role == "tool";
                    if !previous_is_tool {
                        out.push_str("<|im_start|>user");
                    }
                    out.push_str("\n<tool_response>\n");
                    out.push_str(content);
                    out.push_str("\n</tool_response>");
                    let next_is_tool = i < last && messages[i + 1].role == "tool";
                    if i == last || !next_is_tool {
                        out.push_str("<|im_end|>\n");
                        byte_boundaries.push(out.len());
                    }
                }
                other => bail!("unexpected message role: {other}"),
            }
        }

        if add_generation_prompt {
            out.push_str("<|im_start|>assistant\n");
            // Exact boundary right before `<think>\n` or `<think>\n\n</think>\n\n` so toggling
            // `enable_thinking` reuses the entire prompt prefix up to here.
            byte_boundaries.push(out.len());
            if enable_thinking {
                out.push_str("<think>\n");
            } else {
                out.push_str("<think>\n\n</think>\n\n");
            }
        }
        Ok((out, byte_boundaries))
    }

    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[String],
        enable_thinking: bool,
        preserve_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        let text = self.render_chat(
            messages,
            tools,
            enable_thinking,
            preserve_thinking,
            add_generation_prompt,
        )?;
        Ok(self.encode(&text))
    }

    /// Encode a chat prompt along with exact token-count checkpoint hints at semantic
    /// boundaries (`system+tools` end, spaced/recent message ends, and `pre_think` end).
    pub fn encode_chat_with_hints(
        &self,
        messages: &[ChatMessage],
        tools: &[String],
        enable_thinking: bool,
        preserve_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<(Vec<u32>, Vec<usize>)> {
        let (text, byte_boundaries) = self.render_chat_with_boundaries(
            messages,
            tools,
            enable_thinking,
            preserve_thinking,
            add_generation_prompt,
        )?;
        let tokens = self.encode(&text);
        if byte_boundaries.is_empty() || tokens.is_empty() {
            return Ok((tokens, Vec::new()));
        }

        // Select high-value boundaries: first (system+tools), last two (last message & pre_think),
        // and intermediate message boundaries spaced by >= 2048 bytes to bound encode work.
        let mut selected_bytes = Vec::new();
        let n = byte_boundaries.len();
        let mut last_kept = 0usize;
        for (idx, &b) in byte_boundaries.iter().enumerate() {
            let is_first = idx == 0;
            let is_tail = idx + 2 >= n;
            if is_first || is_tail || b.saturating_sub(last_kept) >= 2048 {
                if selected_bytes.last().copied() != Some(b) && b > 0 && b < text.len() {
                    selected_bytes.push(b);
                    last_kept = b;
                }
            }
        }

        let mut hints = Vec::with_capacity(selected_bytes.len());
        let mut prev_b = 0usize;
        let mut prev_t = 0usize;
        for b in selected_bytes {
            let seg = self.encode(&text[prev_b..b]);
            if prev_t + seg.len() <= tokens.len() && tokens[prev_t..prev_t + seg.len()] == seg[..] {
                prev_t += seg.len();
                prev_b = b;
                if hints.last().copied() != Some(prev_t) && prev_t > 0 && prev_t < tokens.len() {
                    hints.push(prev_t);
                }
            } else {
                // Fallback to full-prefix encode if a BPE merge crossed the boundary.
                let prefix = self.encode(&text[..b]);
                let lcp = tokens
                    .iter()
                    .zip(prefix.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                if lcp > prev_t && lcp < tokens.len() {
                    prev_t = lcp;
                    prev_b = b;
                    if hints.last().copied() != Some(lcp) {
                        hints.push(lcp);
                    }
                }
            }
        }
        Ok((tokens, hints))
    }
}

pub fn selftest(model: &str, text: &str) -> Result<()> {
    let file = GgufFile::open(model)?;
    let tokenizer = Tokenizer::from_gguf(&file)?;
    let ids = tokenizer.encode(text);
    println!("vocab: {}, bos {:?}, eos {:?}", tokenizer.vocab_size, tokenizer.bos, tokenizer.eos);
    println!("text:  {text:?}");
    println!("ids:   {ids:?}");
    let pieces: Vec<&str> = ids
        .iter()
        .map(|&id| tokenizer.token_text(id).unwrap_or("?"))
        .collect();
    println!("pieces: {pieces:?}");
    println!("decoded: {:?}", tokenizer.decode(&ids));
    let roundtrip = tokenizer.encode(&tokenizer.decode(&ids));
    println!("re-encoded equal: {}", roundtrip == ids);
    Ok(())
}

pub fn chat_selftest(model: &str, text: &str, with_tools: bool, thinking: bool) -> Result<()> {
    let file = GgufFile::open(model)?;
    let tokenizer = Tokenizer::from_gguf(&file)?;
    let messages = vec![
        ChatMessage {
            role: "system".into(),
            content: "You are a concise assistant.".into(),
            ..Default::default()
        },
        ChatMessage {
            role: "user".into(),
            content: text.into(),
            ..Default::default()
        },
    ];
    let tools = if with_tools {
        vec![
            r#"{"type": "function", "function": {"name": "read_file", "description": "Read a text file from disk", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path to read"}}, "required": ["path"]}}}"#.to_string(),
        ]
    } else {
        Vec::new()
    };
    let prompt = tokenizer.render_chat(&messages, &tools, thinking, false, true)?;
    println!("--- prompt ---\n{prompt}\n--- end ---");
    let ids = tokenizer.encode(&prompt);
    println!("ids: {ids:?}");
    println!("decoded: {:?}", tokenizer.decode(&ids));
    Ok(())
}
