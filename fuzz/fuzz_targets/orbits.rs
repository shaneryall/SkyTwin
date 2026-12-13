#![no_main]
use libfuzzer_sys::fuzz_target;
use skytwin_core::target::{parse_tle_file, Brightness};
use skytwin_core::time::Utc;

fuzz_target!(|text: &str| {
    if text.len() <= 16384 {
        let _ = parse_tle_file(text, &Brightness::Mag(10.0));
        let _ = Utc::parse(text);
    }
});
