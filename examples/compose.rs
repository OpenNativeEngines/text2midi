use std::{env, fs, path::PathBuf};
use text2midi::draft::{
    Engine, Instrument::Program, Instruments, Meter, PreferenceStrategy, Request, Seed,
    Temperature, Tempo, TimeSignature, TokenBudget,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_dir = env::args_os()
        .nth(1)
        .ok_or("Pass the parent of the text2midi model directory")?;
    let output = PathBuf::from(env::args_os().nth(2).ok_or("Pass a .mid destination")?);
    let mut engine =
        Engine::load(model_dir)?.with_default_preference_strategy(PreferenceStrategy::Weighted);
    let request = Request::new("A relaxed evening jazz session")
        .seed(Seed::Fixed(133))
        .temperature(Temperature::Fixed(0.9))
        .token_budget(TokenBudget::Exact(512))
        .require(Instruments::AtLeast(vec![Program(0)]))
        .require(Instruments::Exclude(vec![Program(30)]))
        .require(Tempo::Between(100..=130))
        .prefer(Instruments::AtLeast(vec![Program(65)]).weight(10))
        .prefer(Tempo::Exact(110).weight(8))
        .prefer(TimeSignature::Exact(Meter::FourFour).weight(5));

    let song = engine.generate(&request)?;
    fs::write(output, song.midi())?;
    println!("Seed {} produced {} notes", song.seed(), song.note_count);
    Ok(())
}
