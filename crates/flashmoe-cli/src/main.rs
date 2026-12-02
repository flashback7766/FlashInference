use anyhow::{Result, bail};
use flashmoe_core::{aced, aced_gpu, forward, gdn, gemv, gguf, mem, model, runtime, tokenizer, vk};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "flashmoe",
    version,
    about = "Vulkan-first MoE inference engine for RDNA2"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect a GGUF model and print the per-token byte budget
    Inspect {
        path: PathBuf,
        /// Context length used for the KV-cache estimate
        #[arg(long, default_value_t = 32768)]
        ctx: u32,
        /// KV cache type for K: f16, q8_0, q4_0
        #[arg(long, default_value = "q8_0")]
        kv_k: String,
        /// KV cache type for V: f16, q8_0, q4_0
        #[arg(long, default_value = "q8_0")]
        kv_v: String,
    },
    /// Inspect an ACED / FlashLM GGUF and print its architecture summary
    AcedInspect {
        model: PathBuf,
        /// Print every tensor with dims, type and byte size
        #[arg(long)]
        tensors: bool,
    },
    /// Run the ACED CPU reference forward on token IDs (no KV cache)
    AcedForward {
        model: PathBuf,
        #[arg(long, value_delimiter = ',')]
        tokens: Vec<usize>,
        /// Dump raw f32 logits [tokens x vocab] for comparison with PyTorch
        #[arg(long)]
        dump: Option<PathBuf>,
        #[arg(long, default_value_t = 5)]
        top: usize,
    },
    /// Quantize an F32 ACED GGUF into compact mixed IQ4_XS + Q8_0
    AcedQuantize {
        src: PathBuf,
        dst: PathBuf,
    },
    /// Verify incremental AcedSession (KDA + Global KV cache) against full oracle
    AcedParity {
        model: PathBuf,
        #[arg(long, value_delimiter = ',')]
        tokens: Vec<usize>,
    },
    /// Generate tokens incrementally with AcedSession (CPU)
    AcedGen {
        model: PathBuf,
        #[arg(long, value_delimiter = ',')]
        tokens: Vec<usize>,
        #[arg(long, default_value_t = 16)]
        max_new: usize,
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        #[arg(long, default_value_t = 20)]
        top_k: usize,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
    },
    /// Verify Vulkan AcedGpuSession against CPU AcedSession oracle
    AcedGpuParity {
        model: PathBuf,
        #[arg(long, value_delimiter = ',')]
        tokens: Vec<usize>,
    },
    /// Generate tokens incrementally with Vulkan AcedGpuSession (GPU)
    AcedGpuGen {
        model: PathBuf,
        #[arg(long, value_delimiter = ',')]
        tokens: Vec<usize>,
        #[arg(long, default_value_t = 64)]
        max_new: usize,
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        #[arg(long, default_value_t = 20)]
        top_k: usize,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
    },
    /// Benchmark prefill + decode throughput on Vulkan AcedGpuSession
    AcedGpuBench {
        model: PathBuf,
        #[arg(long, default_value_t = 10000)]
        prefill: usize,
        #[arg(long, default_value_t = 2000)]
        decode: usize,
    },
    /// Print the selected Vulkan device and its features
    Device,
    /// Run a Vulkan compute self-test
    Selftest,
    /// Run the Q4_K GEMV kernel against a CPU reference
    GemvQ4k {
        #[arg(long, default_value_t = 8)]
        rows: u32,
        #[arg(long, default_value_t = 2048)]
        cols: u32,
    },
    /// Run the IQ4_XS GEMV kernel against a CPU reference
    GemvIq4xs {
        #[arg(long, default_value_t = 8)]
        rows: u32,
        #[arg(long, default_value_t = 2048)]
        cols: u32,
    },
    /// Run the Q6_K GEMV kernel against a CPU reference
    GemvQ6k {
        #[arg(long, default_value_t = 8)]
        rows: u32,
        #[arg(long, default_value_t = 2048)]
        cols: u32,
    },
    /// Run the Q8_0 GEMV kernel against a CPU reference
    GemvQ8_0 {
        #[arg(long, default_value_t = 8)]
        rows: u32,
        #[arg(long, default_value_t = 2048)]
        cols: u32,
    },
    /// Run the Q5_K GEMV kernel against a CPU reference
    GemvQ5k {
        #[arg(long, default_value_t = 8)]
        rows: u32,
        #[arg(long, default_value_t = 2048)]
        cols: u32,
    },
    /// Run the Q4_0 GEMV kernel against a CPU reference
    GemvQ4_0 {
        #[arg(long, default_value_t = 8)]
        rows: u32,
        #[arg(long, default_value_t = 2048)]
        cols: u32,
    },
    /// Run GEMV on a real tensor from a GGUF file
    GemvTensor {
        model: PathBuf,
        tensor: String,
        #[arg(long, default_value_t = 256)]
        rows: usize,
        /// Force the host-visible (heap 0) memory type
        #[arg(long)]
        host: bool,
    },
    /// Benchmark batched K=1..8 dot4 GEMV on a tensor
    GemvKBench {
        model: PathBuf,
        tensor: String,
        #[arg(long, default_value_t = 0)]
        rows: usize,
    },
    /// Verify the GDN decode step against a CPU reference
    GdnTest {
        #[arg(long, default_value_t = 4)]
        heads: u32,
        #[arg(long, default_value_t = 2)]
        kv_heads: u32,
        #[arg(long, default_value_t = 8)]
        state: u32,
    },
    /// GEMV on a GGUF tensor imported directly from mmap, zero-copy
    ImportTest {
        model: PathBuf,
        tensor: String,
        #[arg(long, default_value_t = 256)]
        rows: usize,
    },
    /// Load one layer into the zero-copy runtime and test a linear
    RuntimeTest {
        model: PathBuf,
        tensor: String,
        #[arg(long, default_value_t = 64)]
        rows: usize,
        #[arg(long, default_value_t = 1)]
        layers: usize,
    },
    /// Run the full qwen35moe forward on token IDs
    ForwardTest {
        model: PathBuf,
        #[arg(long, value_delimiter = ',')]
        tokens: Vec<usize>,
        #[arg(long, default_value_t = 8)]
        max_new: usize,
    },
    /// Verify batched GEMV against single-dispatch GEMV on layer 0
    BatchTest { model: PathBuf },
    /// Verify prefill IQ4_XS batching against per-token GEMV
    PrefillTest {
        model: PathBuf,
        tensor: String,
        #[arg(long, default_value_t = 16)]
        tokens: usize,
        #[arg(long, default_value_t = 256)]
        rows: usize,
        #[arg(long, default_value_t = 1)]
        layers: usize,
    },
    /// Print the first values of a token embedding
    EmbedTest {
        model: PathBuf,
        token: usize,
        #[arg(long, default_value_t = 8)]
        count: usize,
    },
    /// Print dequantized first row of a tensor
    DequantTest {
        model: PathBuf,
        tensor: String,
        #[arg(long, default_value_t = 16)]
        count: usize,
    },
    /// Benchmark grouped MoE on one layer
    MoeTest {
        model: PathBuf,
        #[arg(long, default_value_t = 1024)]
        tokens: usize,
        #[arg(long, default_value_t = 0)]
        layer: usize,
    },
    /// Compare GPU prefill attention with the CPU reference
    AttentionGpuTest {
        model: PathBuf,
        #[arg(long, default_value_t = 16)]
        tokens: usize,
        #[arg(long, default_value_t = 3)]
        layer: usize,
    },
    /// Check weight buffers against load-time CRCs (and repair)
    IntegrityCheck {
        model: PathBuf,
        #[arg(long)]
        repair: bool,
    },
    /// Flip a bit and verify detection and repair
    IntegrityTest {
        model: PathBuf,
        #[arg(long, default_value = "blk.0.attn_qkv.weight")]
        tensor: String,
        #[arg(long, default_value_t = 0)]
        byte: u64,
    },
    /// Verify one batched layer against the per-token layer
    PrefillLayerTest {
        model: PathBuf,
        #[arg(long, default_value_t = 0)]
        layer: usize,
        #[arg(long, default_value_t = 8)]
        tokens: usize,
        #[arg(long, default_value_t = 4)]
        chunk: usize,
    },
    /// Benchmark chunked prefill
    PrefillRun {
        model: PathBuf,
        #[arg(long, default_value_t = 9419)]
        token: usize,
        #[arg(long, default_value_t = 1024)]
        total: usize,
        #[arg(long, default_value_t = 64)]
        chunk: usize,
        #[arg(long, default_value_t = 40)]
        layers: usize,
        #[arg(long)]
        serial: bool,
        #[arg(long)]
        text_file: Option<PathBuf>,
    },
    /// Load the model weights and context state, then report memory use
    LoadTest {
        model: PathBuf,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
    },
    /// Tokenize text with the GGUF vocabulary
    Tokenize { model: PathBuf, text: String },
    /// Render a Qwen chat prompt and print its token IDs
    ChatTest {
        model: PathBuf,
        text: String,
        #[arg(long)]
        tools: bool,
        #[arg(long)]
        no_think: bool,
    },
    /// Probe blk.40 MTP draft accuracy and latency on prompts
    MtpTest {
        model: PathBuf,
        #[arg(long, default_value = "Write a clean binary search function in Rust with unit tests and explain its complexity.")]
        prompt: String,
        #[arg(long, default_value_t = 48)]
        max_new: usize,
    },
    /// Verify multi-token GPU verify pipeline parity and speed
    VerifyTest {
        model: PathBuf,
        #[arg(long, default_value_t = 4)]
        layers: usize,
    },
    /// Benchmark native GPU MTP or EAGLE-3 speculative decoding
    MtpBench {
        model: PathBuf,
        #[arg(long)]
        draft: Option<PathBuf>,
        #[arg(long, default_value = "Write a clean binary search function in Rust with unit tests and explain its complexity.")]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_new: usize,
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        #[arg(long, default_value_t = 20)]
        top_k: usize,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
    },
    /// Surgically requantize one GGUF tensor to IQ4_XS into a new GGUF file
    RequantIq4xs {
        src: PathBuf,
        dst: PathBuf,
        #[arg(long, default_value = "output.weight")]
        tensor: String,
    },
    /// Surgically requantize matching GGUF tensors by suffix to Q8_0 into a new GGUF file
    RequantQ8 {
        src: PathBuf,
        dst: PathBuf,
        #[arg(long, default_value = "ffn_gate_inp.weight")]
        suffix: String,
    },
    /// Convert a HuggingFace EAGLE-3 safetensors directory into a quantized GGUF drafter
    ConvertEagle3 {
        src_dir: PathBuf,
        dst: PathBuf,
        #[arg(long, default_value = "mixed")]
        quant: String,
    },
    /// Dump hidden states (aux [2,20,37]) and top-k target probabilities from a JSONL corpus for EAGLE-3 fine-tuning
    DumpEagle3Data {
        model: PathBuf,
        corpus: PathBuf,
        out_dir: PathBuf,
        #[arg(long, default_value_t = 120000)]
        max_tokens: usize,
        #[arg(long, default_value_t = 768)]
        max_seq_len: usize,
        #[arg(long, default_value_t = 16)]
        top_k: usize,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Commands::Inspect {
            path,
            ctx,
            kv_k,
            kv_v,
        } => {
            let kv_k_bits = kv_bits(&kv_k)?;
            let kv_v_bits = kv_bits(&kv_v)?;
            let file = gguf::GgufFile::open(&path)?;
            let config = model::QwenConfig::parse(&file)?;
            let budget = model::compute_budget(&file, &config, ctx, kv_k_bits, kv_v_bits)?;
            model::print_report(&file, &config, &budget, ctx, kv_k_bits, kv_v_bits);
            Ok(())
        }
        Commands::AcedInspect { model, tensors } => aced::inspect(&model, tensors),
        Commands::AcedForward {
            model,
            tokens,
            dump,
            top,
        } => aced::forward_cli(&model, &tokens, dump.as_deref(), top),
        Commands::AcedQuantize { src, dst } => {
            let file = gguf::GgufFile::open(&src)?;
            let t0 = std::time::Instant::now();
            let (iq4, q8, src_b, dst_b) = file.quantize_aced_mixed(&dst)?;
            println!(
                "quantized {} -> {} in {:.2}s (IQ4_XS={} Q8_0={}): {:.2} MB -> {:.2} MB ({:.2}x)",
                src.display(),
                dst.display(),
                t0.elapsed().as_secs_f64(),
                iq4,
                q8,
                src_b as f64 / (1024.0 * 1024.0),
                dst_b as f64 / (1024.0 * 1024.0),
                src_b as f64 / dst_b.max(1) as f64
            );
            Ok(())
        }
        Commands::AcedParity { model, tokens } => aced::parity_cli(&model, &tokens),
        Commands::AcedGen {
            model,
            tokens,
            max_new,
            temp,
            top_k,
            tokenizer,
        } => aced::gen_cli(&model, &tokens, max_new, temp, top_k, tokenizer.as_deref()),
        Commands::AcedGpuParity { model, tokens } => {
            aced_gpu::gpu_parity_cli(&model, &tokens)
        }
        Commands::AcedGpuGen {
            model,
            tokens,
            max_new,
            temp,
            top_k,
            tokenizer,
        } => aced_gpu::gpu_gen_cli(&model, &tokens, max_new, temp, top_k, tokenizer.as_deref()),
        Commands::AcedGpuBench {
            model,
            prefill,
            decode,
        } => aced_gpu::gpu_bench_cli(&model, prefill, decode),
        Commands::Device => {
            let context = vk::Context::new()?;
            vk::print_device(&context);
            Ok(())
        }
        Commands::Selftest => vk::selftest(),
        Commands::GemvQ4k { rows, cols } => gemv::selftest_q4k(rows, cols),
        Commands::GemvIq4xs { rows, cols } => gemv::selftest_iq4xs(rows, cols),
        Commands::GemvQ6k { rows, cols } => gemv::selftest_q6k(rows, cols),
        Commands::GemvQ8_0 { rows, cols } => gemv::selftest_q8_0(rows, cols),
        Commands::GemvQ5k { rows, cols } => gemv::selftest_q5k(rows, cols),
        Commands::GemvQ4_0 { rows, cols } => gemv::selftest_q4_0(rows, cols),
        Commands::GemvTensor {
            model,
            tensor,
            rows,
            host,
        } => gemv::run_tensor(&model.to_string_lossy(), &tensor, rows, host),
        Commands::GemvKBench {
            model,
            tensor,
            rows,
        } => flashmoe_core::runtime::gemv_k_bench(&model.to_string_lossy(), &tensor, rows),
        Commands::GdnTest {
            heads,
            kv_heads,
            state,
        } => gdn::selftest(heads, kv_heads, state),
        Commands::ImportTest {
            model,
            tensor,
            rows,
        } => gemv::import_test(&model.to_string_lossy(), &tensor, rows),
        Commands::RuntimeTest {
            model,
            tensor,
            rows,
            layers,
        } => runtime::selftest(&model.to_string_lossy(), &tensor, rows, layers),
        Commands::ForwardTest {
            model,
            tokens,
            max_new,
        } => forward::selftest(&model.to_string_lossy(), &tokens, max_new),
        Commands::BatchTest { model } => runtime::batch_selftest(&model.to_string_lossy()),
        Commands::PrefillTest {
            model,
            tensor,
            tokens,
            rows,
            layers,
        } => runtime::prefill_selftest(&model.to_string_lossy(), &tensor, tokens, rows, layers),
        Commands::EmbedTest {
            model,
            token,
            count,
        } => runtime::embed_test(&model.to_string_lossy(), token, count),
        Commands::DequantTest {
            model,
            tensor,
            count,
        } => runtime::dequant_test(&model.to_string_lossy(), &tensor, count),
        Commands::MoeTest {
            model,
            tokens,
            layer,
        } => forward::moe_bench(&model.to_string_lossy(), tokens, layer),
        Commands::AttentionGpuTest {
            model,
            tokens,
            layer,
        } => forward::attention_gpu_selftest(&model.to_string_lossy(), tokens, layer),
        Commands::IntegrityCheck { model, repair } => {
            runtime::integrity_check(&model.to_string_lossy(), repair)
        }
        Commands::IntegrityTest {
            model,
            tensor,
            byte,
        } => runtime::integrity_selftest(&model.to_string_lossy(), &tensor, byte),
        Commands::PrefillLayerTest {
            model,
            layer,
            tokens,
            chunk,
        } => forward::prefill_layer_selftest(&model.to_string_lossy(), layer, tokens, chunk),
        Commands::PrefillRun {
            model,
            token,
            total,
            chunk,
            layers,
            serial,
            text_file,
        } => {
            let model_path = model.to_string_lossy().to_string();
            if let Some(file) = text_file {
                let text = std::fs::read_to_string(&file)?;
                let gguf = gguf::GgufFile::open(&model)?;
                let tokenizer = tokenizer::Tokenizer::from_gguf(&gguf)?;
                let ids = tokenizer.encode_plain(&text);
                let ids: Vec<usize> = ids.iter().map(|&id| id as usize).collect();
                forward::prefill_bench_ids(&model_path, &ids, chunk, layers, serial)
            } else {
                forward::prefill_bench(&model_path, token, total, chunk, layers, serial)
            }
        }
        Commands::LoadTest { model, ctx } => {
            let before = mem::meminfo();
            let started = std::time::Instant::now();
            let rt = runtime::Runtime::load(&model.to_string_lossy(), Some(40))?;
            let loaded = started.elapsed();
            let session = forward::Session::new(Box::new(rt), ctx)?;
            let after = mem::meminfo();
            println!(
                "loaded {} layers, ctx {ctx}, weights {}, {:.2}s",
                session.main_layers,
                mem::format_gib(session.rt.total_weight_bytes()),
                loaded.as_secs_f64()
            );
            println!(
                "RAM: before {} available, after {} available, reserve {}",
                mem::format_gib(before.available),
                mem::format_gib(after.available),
                mem::format_gib(mem::reserve_bytes())
            );
            Ok(())
        }
        Commands::Tokenize { model, text } => {
            tokenizer::selftest(&model.to_string_lossy(), &text)
        }
        Commands::ChatTest {
            model,
            text,
            tools,
            no_think,
        } => tokenizer::chat_selftest(&model.to_string_lossy(), &text, tools, !no_think),
        Commands::MtpTest {
            model,
            prompt,
            max_new,
        } => {
            let gguf = gguf::GgufFile::open(&model)?;
            let tok = tokenizer::Tokenizer::from_gguf(&gguf)?;
            let msgs = vec![tokenizer::ChatMessage {
                role: "user".into(),
                content: prompt,
                ..Default::default()
            }];
            let rendered = tok.render_chat(&msgs, &[], false, false, true)?;
            let prompt_ids: Vec<usize> = tok.encode(&rendered).into_iter().map(|id| id as usize).collect();
            let out_ids = forward::mtp_selftest(&model.to_string_lossy(), &prompt_ids, max_new)?;
            let gen_u32: Vec<u32> = out_ids.into_iter().map(|id| id as u32).collect();
            println!("generated text: {:?}", tok.decode(&gen_u32));
            Ok(())
        }
        Commands::VerifyTest { model, layers } => {
            forward::verify_selftest(&model.to_string_lossy(), layers)
        }
        Commands::MtpBench {
            model,
            draft,
            prompt,
            max_new,
            temp,
            top_k,
            top_p,
        } => {
            let gguf = gguf::GgufFile::open(&model)?;
            let tok = tokenizer::Tokenizer::from_gguf(&gguf)?;
            let msgs = vec![tokenizer::ChatMessage {
                role: "user".into(),
                content: prompt,
                ..Default::default()
            }];
            let rendered = tok.render_chat(&msgs, &[], false, false, true)?;
            let prompt_ids: Vec<usize> = tok.encode(&rendered).into_iter().map(|id| id as usize).collect();
            let params = forward::SampleParams {
                temperature: temp,
                top_k: if temp <= 0.0 { 1 } else { top_k },
                top_p: if temp <= 0.0 { 1.0 } else { top_p },
            };
            let out_ids = forward::mtp_bench_with_params(&model.to_string_lossy(), draft.as_deref(), &prompt_ids, max_new, params)?;
            let gen_u32: Vec<u32> = out_ids.into_iter().map(|id| id as u32).collect();
            println!("generated text: {:?}", tok.decode(&gen_u32));
            Ok(())
        }
        Commands::RequantIq4xs { src, dst, tensor } => {
            let gguf = gguf::GgufFile::open(&src)?;
            gguf.requant_tensor_iq4xs(&dst, &tensor)?;
            println!("requantized '{}' -> {}", tensor, dst.display());
            Ok(())
        }
        Commands::RequantQ8 { src, dst, suffix } => {
            let gguf = gguf::GgufFile::open(&src)?;
            let n = gguf.requant_tensors_q8_0(&dst, &suffix)?;
            println!("requantized {} tensor(s) matching '*{}' -> {}", n, suffix, dst.display());
            Ok(())
        }
        Commands::ConvertEagle3 { src_dir, dst, quant } => {
            flashmoe_core::eagle3::convert_eagle3_safetensors_to_gguf(&src_dir, &dst, &quant)?;
            println!("converted EAGLE-3 '{}' ({}) -> {}", src_dir.display(), quant, dst.display());
            Ok(())
        }
        Commands::DumpEagle3Data {
            model,
            corpus,
            out_dir,
            max_tokens,
            max_seq_len,
            top_k,
        } => {
            flashmoe_core::forward::dump_eagle3_dataset(
                &model,
                &corpus,
                &out_dir,
                max_tokens,
                max_seq_len,
                top_k,
            )
        }
    }
}

fn kv_bits(name: &str) -> Result<f64> {
    match name {
        "f16" => Ok(16.0),
        "q8_0" => Ok(8.5),
        "q4_0" => Ok(4.5),
        other => bail!("unknown KV type '{other}' (use f16, q8_0 or q4_0)"),
    }
}
