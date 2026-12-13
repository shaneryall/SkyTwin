#![no_main]
use libfuzzer_sys::fuzz_target;
use skytwin_core::camera::Camera;
use skytwin_core::catalog::{parse_csv_stars, CsvCatalog};
use skytwin_core::wcs::{Pointing, TanWcs};

fuzz_target!(|text: &str| {
    if text.len() > 65536 {
        return;
    }
    let c = CsvCatalog {
        path: "stars.csv".into(),
        columns: Default::default(),
        epoch_jyear: 2016.0,
    };
    let p = Pointing {
        ra_deg: 0.0,
        dec_deg: 0.0,
        roll_deg: 0.0,
    };
    let wcs = TanWcs::from_pointing(&p, 64, 64, 1.0);
    let _ = parse_csv_stars(text, &c, &wcs, &Camera::default(), 16.0, None, 0.0);
});
