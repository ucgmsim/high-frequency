//! Production-scale benchmark: one real Alpine Fault slip model at five stations.
//!
//! # Why this is not in `whole.rs`
//!
//! `whole.rs` builds uniform faults in code. What is measured here is a *real* rupture's
//! structure -- 189 segments whose rupture times run to 383 s, diced 1.6 km, recorded for
//! 470 s -- so the slip model is read from a file. The velocity model is the committed
//! fixture and the configuration is written out below.
//!
//! # What it prints, and which numbers matter
//!
//! Wall clock drifts 1-3% on a loaded machine, as large as many effects worth measuring, so
//! the load-bearing output is the **census**: pairs attempted, pairs whose window fell
//! entirely outside the record, and transform samples computed against samples that reached
//! it. Those are deterministic integers.
//!
//! # Running it
//!
//! ```text
//! HB_STOCH=~/tmp/alpine_hf_test/realisation.stoch cargo bench --bench alpine
//! perf stat -e instructions,cycles -- cargo bench --bench alpine
//! ```
//!
//! `HB_STOCH` defaults to the committed `alpine_base_r1.stoch`, which is a single 257x11
//! segment — enough to exercise the path, an order of magnitude short of the real thing.
//! `HB_STATIONS` takes a comma-separated subset of the names below; a full five-station run
//! on the real deck is minutes, not seconds.

use std::path::{Path, PathBuf};
use std::time::Instant;

use hb_high::config::{
    HfConfig, PathDurationModel, PathParameters, RayType, RecordParameters, RuptureVelocity,
    SiteParameters, SourceParameters,
};
use hb_high::input::{Moment, Segment, Station, StochModel, Subfault, build_velocity_model};
use hb_high::state::{InputLayer, VelocityModelInput};

/// The `hf` block of `Rupture 71072`, the realisation this baseline is taken from, and the
/// `domain.duration` and `dt` its production run used.
///
/// Two of these are not the file's literal values:
///
/// * `calpha` is `-99.0` in the file, which is the "use the default" sentinel, so 0.1 stands
///   here. Getting this wrong makes every non-strike-slip corner frequency negative.
/// * `vs_moho` is `999.9`, i.e. above every layer, so the model is not truncated.
const DURATION_S: f32 = 470.0;
const DT_S: f32 = 0.005;
const VS_MOHO_KM_S: f64 = 999.9;

fn config() -> HfConfig {
    HfConfig {
        source: SourceParameters {
            czero: 2.1,
            calpha: 0.1,
            rupture_velocity: RuptureVelocity {
                frac: 0.8,
                shallow: 0.6,
                deep: 0.6,
                rv_sig1: 0.1,
            },
        },
        path: PathParameters {
            rayset: vec![RayType(1)],
            path_duration: PathDurationModel::from_deck(11)
                .expect("11 is Boore & Thompson (2014) WUS"),
        },
        site: SiteParameters { f_max_hz: 10.0 },
        record: RecordParameters {
            duration_s: DURATION_S,
            dt_s: DT_S,
        },
    }
}

/// Five stations spanning the geometry, nearest grid point to each named place.
///
/// Chosen rather than sampled because runtime depends strongly on where the station is (the
/// same subfaults have been measured costing 8.6x more at one station than another). These
/// bracket it: on the fault, near it, and 250, 500 and 800 km out. Taupo is the northern
/// limit worth simulating for this rupture.
const STATIONS: &[(&str, f32, f32)] = &[
    ("FJDS", -43.389137, 170.184_23),    // Franz Josef, on the fault
    ("HMCS", -42.716922, 170.963_96),    // Hokitika
    ("dJRHSCA", -43.531956, 172.635_47), // Christchurch
    ("kBN8GWE", -41.288177, 174.776_98), // Wellington
    ("TPPS", -38.686325, 176.067_47),    // Taupo
];

/// `hf_seed` from the realisation, offset per station.
///
/// Every station gets an independent stream from its own seed, so the offset is an identity
/// rather than an ordering — `Simulator::run` takes `&self` and nothing crosses between them.
const HF_SEED: u64 = 362_950_150;

/// Record RMS at one station over `count` seeds, with the scatter that makes the mean
/// interpretable.
///
/// A single seed's record energy can move 20% between two correct realisations, so compare
/// means against the standard error, not single seeds.
fn seed_scan(simulator: &hb_high::sim::Simulator, wanted: &Option<Vec<String>>, count: u64) {
    println!(
        "{:<10} {:>6}  {:>12} {:>12} {:>9}",
        "station", "seeds", "mean RMS", "sd", "sd/mean"
    );

    for (index, &(name, latitude, longitude)) in STATIONS.iter().enumerate() {
        if let Some(wanted) = wanted
            && !wanted.iter().any(|w| w == name)
        {
            continue;
        }

        let root = HF_SEED.wrapping_add((index as u64) << 32);
        let values: Vec<f64> = (0..count)
            .map(|k| {
                let station = Station {
                    kappa_s: 0.045,
                    q_exponent: 0.6,
                    name: name.to_owned(),
                    latitude,
                    longitude,
                };
                let acc = simulator.run(station, root.wrapping_add(k)).acc;
                // Over all three components together: one number per record.
                let sum: f64 = acc.iter().map(|&x| x as f64 * x as f64).sum();
                (sum / acc.len() as f64).sqrt()
            })
            .collect();

        let mean = values.iter().sum::<f64>() / count as f64;
        // Sample standard deviation: the seeds are a sample of the realisation ensemble, not
        // the whole of it.
        let variance =
            values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (count as f64 - 1.0);
        let sd = variance.sqrt();
        println!(
            "{name:<10} {count:>6}  {mean:>12.6} {sd:>12.6} {:>8.2}%",
            100.0 * sd / mean
        );
    }
}

/// How runtime scales with the two things a campaign can choose: how much fault to rupture and
/// how many stations to record it at. Emits CSV on stdout.
///
/// **Fault size** is swept by taking the first `k` segments -- a shorter rupture on the same
/// fault system -- against a fixed station set. Runtime need not be linear in subfault count,
/// because a longer rupture also puts subfaults further from the station and lengthens their
/// windows.
///
/// **Station count** is swept against a fixed fault, over nested prefixes of the station
/// list. It should be linear, since `Simulator::run` shares nothing between stations; the
/// per-station scatter shows how well a single station predicts a larger run.
fn scaling(
    slip: &StochModel,
    vmod: &VelocityModelInput,
    config: &HfConfig,
    stations: &[(String, f32, f32)],
) {
    println!(
        "sweep,segments,subfaults,stations,wall_s,wall_s_per_station,pairs,samples,useful_pct"
    );

    let run = |sweep: &str, segments: usize, count: usize| {
        let subset = StochModel::new(slip.segments[..segments].to_vec());
        let subfaults: usize = subset.segments.iter().map(Segment::subfault_total).sum();
        let simulator = hb_high::sim::Simulator::new(config, &subset, vmod)
            .expect("a subset of a stoch file is diced the same way as the whole");

        let start = Instant::now();
        let (mut pairs, mut computed, mut landed) = (0usize, 0usize, 0usize);
        for (index, (name, latitude, longitude)) in stations.iter().take(count).enumerate() {
            let station = Station {
                kappa_s: 0.045,
                q_exponent: 0.6,
                name: name.clone(),
                latitude: *latitude,
                longitude: *longitude,
            };
            let census = simulator
                .run(station, HF_SEED.wrapping_add(index as u64))
                .census;
            pairs += census.pairs_attempted;
            computed += census.samples_computed;
            landed += census.samples_accumulated;
        }
        let wall = start.elapsed().as_secs_f64();
        let useful = if computed == 0 {
            0.0
        } else {
            100.0 * landed as f64 / computed as f64
        };
        println!(
            "{sweep},{segments},{subfaults},{count},{wall:.3},{:.3},{pairs},{computed},{useful:.2}",
            wall / count as f64
        );
    };

    // Roughly halving the fault each step, down to a single segment.
    let total = slip.segments.len();
    let mut sizes: Vec<usize> = Vec::new();
    let mut size = total;
    while size >= 1 {
        sizes.push(size);
        size /= 2;
    }
    sizes.reverse();
    for &segments in &sizes {
        run("fault", segments, 4.min(stations.len()));
    }

    // A fault big enough to be representative and small enough that 31 station-runs is
    // minutes rather than an hour.
    let mid = (total / 4).max(1);
    let mut count = 1;
    while count <= stations.len() {
        run("stations", mid, count);
        count *= 2;
    }
}

/// Read `name lat lon` per line. Used by the scaling sweep, which needs more stations than the
/// five named ones and needs them nested.
fn stations_from_file(path: &Path) -> Vec<(String, f32, f32)> {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let mut field = line.split_ascii_whitespace();
            let mut next = || field.next().expect("each line is `name lat lon`");
            let name = next().to_owned();
            let latitude: f32 = next().parse().expect("latitude");
            let longitude: f32 = next().parse().expect("longitude");
            (name, latitude, longitude)
        })
        .collect()
}

fn repository_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Read the crate's committed velocity-model fixture: a layer count, then one
/// `thickness vp vs rho qp qs` row each.
///
/// This fixture is identical to `Rupture 71072`'s own `hf_velocity_model_1d`, so only the
/// slip model comes from outside the repository.
fn velocity_model() -> VelocityModelInput {
    let path = repository_root().join("harness/fixtures/velocity_model");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    let mut tokens = text.split_ascii_whitespace();
    let count: usize = tokens
        .next()
        .and_then(|t| t.parse().ok())
        .expect("the fixture starts with a layer count");

    let layers: Vec<InputLayer> = (0..count)
        .map(|k| {
            let mut next = || -> f64 {
                tokens
                    .next()
                    .and_then(|t| t.parse().ok())
                    .unwrap_or_else(|| panic!("layer {k} of {count} is short or malformed"))
            };
            InputLayer {
                // Filled by `build_velocity_model`, which accumulates it from the thicknesses.
                depth_km: 0.0,
                thickness_km: next() as f32,
                vp_km_s: next(),
                vsh_km_s: next(),
                density_g_cm3: next(),
                attenuation_p: next() as f32,
                attenuation_s: next() as f32,
            }
        })
        .collect();

    build_velocity_model(&layers, VS_MOHO_KM_S).expect("the fixture model is well formed")
}

/// Read a `.stoch` slip model.
///
/// The format is whitespace-delimited throughout, so it is one token stream rather than a
/// line parser:
///
/// ```text
/// segment_count
/// per segment:  lon lat nx nw dx dw
///               strike dip rake top_depth hyp_along hyp_down
///               nx*nw slip, then nx*nw rise time, then nx*nw rupture time
/// ```
///
/// Each block runs down-dip rows outermost with the along-strike index fastest, which is the
/// order [`Segment::new`] wants its grid in — so the values go straight in with no transpose.
///
/// The format holds slip in cm, which the 1-D model's rigidity at each row's centre turns into
/// the moment the simulation takes.
fn slip_model(path: &Path, vmod: &VelocityModelInput) -> StochModel {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    let mut tokens = text.split_ascii_whitespace();
    let mut next = |what: &str| -> f64 {
        tokens
            .next()
            .and_then(|t| t.parse().ok())
            .unwrap_or_else(|| panic!("{} ran out at {what}", path.display()))
    };

    let segment_count = next("the segment count") as usize;
    let segments: Vec<Segment> = (0..segment_count)
        .map(|_| {
            let fault_lon_deg = next("longitude") as f32;
            let fault_lat_deg = next("latitude") as f32;
            let along_strike_count = next("nx") as usize;
            let down_dip_count = next("nw") as usize;
            let subfault_length_km = next("dx") as f32;
            let subfault_width_km = next("dw") as f32;
            let strike_deg = next("strike") as f32;
            let dip_deg = next("dip") as f32;
            let rake_deg = next("rake") as f32;
            let top_depth_km = next("top depth") as f32;
            let hypocentre_along_strike_km = next("along-strike hypocentre") as f32;
            let hypocentre_down_dip_km = next("down-dip hypocentre") as f32;

            let total = along_strike_count * down_dip_count;
            let mut block = |what: &'static str| -> Vec<f32> {
                (0..total).map(|_| next(what) as f32).collect()
            };
            let (slip, rise, rupture) = (block("slip"), block("rise time"), block("rupture time"));

            let row_step_km = subfault_width_km * dip_deg.to_radians().sin();
            let moment = |k: usize| {
                let row = (k / along_strike_count) as f32;
                let depth_km = top_depth_km + (row + 0.5) * row_step_km;
                let layer = vmod
                    .iter()
                    .find(|layer| depth_km <= layer.depth_km)
                    .unwrap_or(&vmod[vmod.len() - 1]);
                let rigidity = layer.vsh_km_s * layer.vsh_km_s * layer.density_g_cm3;
                let area_km2 = (subfault_length_km * subfault_width_km) as f64;
                Moment((slip[k] as f64 * rigidity * area_km2 * 1.0e13) as f32)
            };

            Segment::builder()
                .fault_lon_deg(fault_lon_deg)
                .fault_lat_deg(fault_lat_deg)
                .along_strike_count(along_strike_count)
                .down_dip_count(down_dip_count)
                .subfault_length_km(subfault_length_km)
                .subfault_width_km(subfault_width_km)
                .strike_deg(strike_deg)
                .dip_deg(dip_deg)
                .rake_deg(rake_deg)
                .top_depth_km(top_depth_km)
                .hypocentre_along_strike_km(hypocentre_along_strike_km)
                .hypocentre_down_dip_km(hypocentre_down_dip_km)
                .subfaults(
                    (0..total)
                        .map(|k| Subfault {
                            moment: moment(k),
                            rise_time_s: rise[k],
                            rupture_time_s: rupture[k],
                            stress_drop_bars: 50.0,
                        })
                        .collect(),
                )
                .build()
        })
        .collect();

    StochModel::new(segments)
}

fn main() {
    let stoch = std::env::var("HB_STOCH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| repository_root().join("harness/fixtures/stoch/alpine_base_r1.stoch"));
    let wanted: Option<Vec<String>> = std::env::var("HB_STATIONS")
        .ok()
        .map(|s| s.split(',').map(|n| n.trim().to_owned()).collect());

    let vmod = velocity_model();
    let slip = slip_model(&stoch, &vmod);
    let subfaults: usize = slip.segments.iter().map(Segment::subfault_total).sum();
    let config = config();

    let build = Instant::now();
    let simulator = hb_high::sim::Simulator::new(&config, &slip, &vmod)
        .expect("every segment of a stoch file is diced the same way");
    let setup_ms = build.elapsed().as_secs_f64() * 1e3;

    println!("deck      {}", stoch.display());
    println!(
        "          {} segments, {subfaults} subfaults, {} rays, {:.0} s record at dt {}",
        slip.segments.len(),
        config.path.rayset.len(),
        DURATION_S,
        DT_S,
    );
    println!(
        "          ndata {}, setup {setup_ms:.1} ms",
        simulator.ndata()
    );
    println!();

    // Scaling sweeps, which need their own station set -- more than five, and nested.
    if let Ok(list) = std::env::var("HB_STATION_LIST") {
        let stations = stations_from_file(Path::new(&list));
        scaling(&slip, &vmod, &config, &stations);
        return;
    }

    // A change that alters which deviates a subfault receives moves every waveform without
    // being wrong. What should not move is the level, a statistic over seeds; this mode
    // measures it.
    if let Ok(seeds) = std::env::var("HB_SEEDS") {
        let count: u64 = seeds.parse().expect("HB_SEEDS is a seed count");
        seed_scan(&simulator, &wanted, count);
        return;
    }

    println!(
        "{:<10} {:>8}  {:>9} {:>8}  {:>13} {:>7}  {:>5} {:>8}",
        "station", "wall s", "pairs", "outside", "samples", "useful", "plans", "peaks lost"
    );

    for (index, &(name, latitude, longitude)) in STATIONS.iter().enumerate() {
        if let Some(wanted) = &wanted
            && !wanted.iter().any(|w| w == name)
        {
            continue;
        }
        let station = Station {
            kappa_s: 0.045,
            q_exponent: 0.6,
            name: name.to_owned(),
            latitude,
            longitude,
        };

        let start = Instant::now();
        let simulation = simulator.run(station, HF_SEED.wrapping_add(index as u64));
        let wall = start.elapsed().as_secs_f64();

        let census = simulation.census;
        println!(
            "{name:<10} {wall:>8.2}  {:>9} {:>8}  {:>13} {:>6.1}%  {:>5} {:>8}",
            census.pairs_attempted,
            census.pairs_outside_record,
            census.samples_computed,
            100.0 * census.useful_fraction(),
            census.transform_lengths,
            simulation.clipping.peaks_lost,
        );
    }
}
