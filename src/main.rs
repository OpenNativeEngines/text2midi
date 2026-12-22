mod metrics;

use std::io::{BufReader, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use serde_json::json;
use text2midi::draft::{Device, Engine, Request, Seed, Temperature, TokenBudget, capabilities};

#[derive(Parser)]
#[command(version, about)]
enum Cli {
    /// Opt in to the experimental Text2midi interface.
    #[command(subcommand)]
    Draft(Operation),
}

#[derive(Subcommand)]
enum Operation {
    /// Describe supported requests without loading a model.
    Capabilities {
        #[arg(long)]
        json: bool,
    },
    /// Compose an editable MIDI file using the local checkpoint.
    GenerateMidi(Generate),
}

#[derive(Args)]
struct Generate {
    /// CPU is the reference. Other providers require a compatible runtime.
    #[arg(long, value_enum, default_value_t = Device::Cpu)]
    device: Device,
    /// Parent of the text2midi model directory.
    #[arg(long)]
    model_dir: PathBuf,
    /// UTF-8 prompt, at most 512 T5 tokens including EOS.
    #[arg(long, required_unless_present = "request")]
    prompt: Option<String>,
    /// Use a complete JSON request instead of generation flags.
    #[arg(long, conflicts_with_all = ["prompt", "seed", "temperature", "token_budget"])]
    request: Option<PathBuf>,
    /// Reuse a specific seed. Omit for a random seed.
    #[arg(long)]
    seed: Option<u32>,
    /// 0 for greedy selection, up to 2. Default 1.
    #[arg(long)]
    temperature: Option<f32>,
    /// Number of music tokens, 1 to 2000. Default 512.
    #[arg(long)]
    token_budget: Option<u16>,
    /// Destination .mid file. Replaced only on success.
    #[arg(long)]
    output: PathBuf,
    /// Print machine-readable results and diagnostics.
    #[arg(long)]
    json: bool,
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

impl Generate {
    fn request(&self) -> Result<Request> {
        if let Some(path) = &self.request {
            let input = BufReader::new(std::fs::File::open(path)?);
            return Ok(serde_json::from_reader(input)?);
        }
        Ok(Request::new(self.prompt.as_deref().unwrap_or_default())
            .seed(self.seed.map(Seed::Fixed).unwrap_or_default())
            .temperature(self.temperature.map(Temperature::Fixed).unwrap_or_default())
            .token_budget(
                self.token_budget
                    .map(TokenBudget::Exact)
                    .unwrap_or_default(),
            ))
    }

    fn run(&self) -> Result<()> {
        if !self
            .output
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("mid"))
        {
            return Err("Use a .mid output file".into());
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = cancelled.clone();
        ctrlc::set_handler(move || flag.store(true, Ordering::Relaxed))?;
        let request = self.request()?;
        request.validate()?;
        let start = Instant::now();
        let mut engine = Engine::load_on(&self.model_dir, self.device)?;
        let load = start.elapsed();
        let composition =
            engine.generate_with_cancel(&request, || cancelled.load(Ordering::Relaxed))?;
        let generation = start.elapsed() - load;
        let mut file = tempfile::NamedTempFile::new_in(self.output.parent().unwrap())?;
        file.write_all(composition.midi())?;
        file.as_file().sync_all()?;
        if cancelled.load(Ordering::Relaxed) {
            return Err("Generation cancelled".into());
        }
        file.persist(&self.output)?;
        if self.json {
            let mut report = serde_json::to_value(&composition)?;
            report["verification_seconds"] = json!(engine.verification_time().as_secs_f64());
            report["load_seconds"] = json!(load.as_secs_f64());
            report["generation_seconds"] = json!(generation.as_secs_f64());
            report["peak_rss_bytes"] = json!(metrics::peak_rss_bytes());
            println!("{report}");
        } else {
            println!(
                "Wrote {} notes to {} with seed {}",
                composition.note_count,
                self.output.display(),
                composition.seed()
            );
        }
        Ok(())
    }
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(error) if error.use_stderr() && std::env::args_os().any(|arg| arg == "--json") => {
            eprintln!("{}", json!({ "error": error.to_string() }));
            return ExitCode::from(2);
        }
        Err(error) => error.exit(),
    };
    match cli {
        Cli::Draft(Operation::Capabilities { json }) => {
            let info = capabilities();
            if json {
                println!("{info}")
            } else {
                println!("{info:#}")
            }
        }
        Cli::Draft(Operation::GenerateMidi(args)) => {
            if let Err(error) = args.run() {
                if args.json {
                    eprintln!("{}", json!({"error": error.to_string()}));
                } else {
                    eprintln!("text2midi: {error}");
                }
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}
