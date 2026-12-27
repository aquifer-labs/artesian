// SPDX-License-Identifier: Apache-2.0

//! `gauge-pareto` — deterministic ART-22 action Pareto frontier, `lexical_v1` RRF, and
//! `task_refs[]` OR-gate check.
//!
//! Usage:
//!   gauge-pareto                          # markdown report for the built-in demo suite
//!   gauge-pareto --json                   # machine-readable JSON (mode: "demo")
//!   gauge-pareto --corpus <path.json>     # certify a real retrieval corpus (mode: "corpus")

use std::fs;
use std::path::PathBuf;

use gauge::{
    ParetoCorpusInput, render_pareto_markdown, run_corpus_pareto_eval, run_demo_pareto_eval,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut json = false;
    let mut corpus_path: Option<PathBuf> = None;
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--json" => json = true,
            "--corpus" => {
                let value = args
                    .get(idx + 1)
                    .ok_or("--corpus requires a JSON file path")?;
                corpus_path = Some(PathBuf::from(value));
                idx += 1;
            }
            other => {
                return Err(format!(
                    "unknown argument {other:?}; usage: gauge-pareto [--json] [--corpus <path.json>]"
                )
                .into());
            }
        }
        idx += 1;
    }

    let report = if let Some(path) = corpus_path {
        let raw = fs::read_to_string(&path)?;
        let input: ParetoCorpusInput = serde_json::from_str(&raw)?;
        run_corpus_pareto_eval(&input)?
    } else {
        run_demo_pareto_eval()
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", render_pareto_markdown(&report));
    }

    if !report.task_refs_or_gate.passed_isolation {
        std::process::exit(1);
    }
    Ok(())
}
