use std::path::PathBuf;
use std::time::Instant;

use aks_core::{SttEngine, SttOpts};
use aks_stt::{WhisperConfig, WhisperCppEngine};

fn models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

fn read_wav(path: &std::path::Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    reader
        .samples::<i16>()
        .map(|s| f32::from(s.expect("sample")) / 32768.0)
        .collect()
}

#[test]
fn transcribes_jfk() {
    let dir = models_dir();
    let model = dir.join("ggml-base.en.bin");
    let wav = dir.join("jfk.wav");
    if !model.is_file() || !wav.is_file() {
        eprintln!("skipping: model or wav missing in {}", dir.display());
        return;
    }
    println!("system info: {}", aks_stt::system_info());
    let engine =
        WhisperCppEngine::load(&model, WhisperConfig::new(cfg!(feature = "metal"))).expect("load");
    let pcm = read_wav(&wav);
    let opts = SttOpts::default();
    for i in 0..2 {
        let t = Instant::now();
        let text = engine.transcribe(&pcm, &opts).expect("transcribe");
        println!("run {i}: {:?} in {:?}", text, t.elapsed());
        assert!(
            text.to_lowercase()
                .contains("ask not what your country can do for you"),
            "unexpected transcript: {text}"
        );
    }
    assert_eq!(engine.transcribe(&[], &opts).expect("empty"), "");
}
