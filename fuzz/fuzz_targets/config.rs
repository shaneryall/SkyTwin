#![no_main]
use libfuzzer_sys::fuzz_target;
use skytwin_core::config_from_value;

fuzz_target!(|data: &[u8]| {
    if data.len() > 65536 {
        return;
    }
    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(data) {
        // Never open a path supplied by the corpus and never allocate an image.
        if !value["instrument"].is_string() {
            let _ = config_from_value(&value, "scene");
        }
        if value.is_object() {
            let _ = config_from_value(&serde_json::json!({"instrument": value}), "profile");
        }
    }
});
