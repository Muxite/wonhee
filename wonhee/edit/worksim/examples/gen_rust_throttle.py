"""Writes rust_throttle.json: the `rustide` spec for "throttling my rust application to achieve enterprise-grade
responsiveness" (codesweat). Run: python3 gen_rust_throttle.py rust_throttle.json"""
import json
import sys

HANDLER = """use crate::{cache, db, router, serialize};
use std::time::{Duration, Instant};

pub struct Response {
    pub status: u16,
    pub body: Vec<u8>,
}

pub async fn handle_request(req: Request) -> Result<Response, Error> {
    let started = Instant::now();
    let route = router::dispatch(&req)?;
    if let Some(hit) = cache::get(&route.key) {
        return Ok(Response::ok(hit));
    }
    let row = db::fetch_row(&route.query).await?;
    let body = serialize::json(&row)?;
    metrics::record("handle_request", started.elapsed());
    Ok(Response::ok(body))
}""".split("\n")
ROUTER = """use crate::handler::Request;
use std::time::Duration;

pub struct Route {
    pub key: String,
    pub query: String,
}

pub fn dispatch(req: &Request) -> Result<Route, Error> {
    let path = req.path().trim_end_matches('/');
    let key = format!("{}:{}", req.method(), path);
    let query = match path {
        "/cart" => "SELECT * FROM carts WHERE id = $1",
        "/checkout" => "SELECT * FROM orders WHERE id = $1",
        _ => return Err(Error::NotFound),
    };
    Ok(Route { key, query: query.into() })
}""".split("\n")
DB = """use sqlx::PgPool;
use std::time::Duration;

pub async fn fetch_row(query: &str) -> Result<Row, Error> {
    let pool = POOL.get().expect("pool initialised");
    let row = sqlx::query(query)
        .fetch_one(pool)
        .await?;
    Ok(Row::from(row))
}""".split("\n")
CACHE = """use dashmap::DashMap;
use std::time::Duration;

static CACHE: Lazy<DashMap<String, Vec<u8>>> = Lazy::new(DashMap::new);

pub fn get(key: &str) -> Option<Vec<u8>> {
    let hit = CACHE.get(key).map(|v| v.clone());
    hit
}

pub fn put(key: String, val: Vec<u8>) {
    CACHE.insert(key, val);
}""".split("\n")
SERIALIZE = """use serde::Serialize;
use std::time::Duration;

pub fn json<T: Serialize>(value: &T) -> Result<Vec<u8>, Error> {
    let bytes = serde_json::to_vec(value)?;
    Ok(bytes)
}""".split("\n")
BENCH = """use criterion::{criterion_group, criterion_main, Criterion};
use checkout_svc::handler::handle_request;

fn bench_handle_request(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    c.bench_function("latency/handle_request", |b| {
        b.to_async(&rt).iter(|| handle_request(fake_request()))
    });
}

criterion_group!(benches, bench_handle_request);
criterion_main!(benches);""".split("\n")
MIDDLEWARE = """use std::time::Duration;

pub async fn auth<B>(req: Request<B>, next: Next<B>) -> Response {
    let token = req.headers().get("authorization");
    if token.is_none() {
        return Response::unauthorized();
    }
    next.run(req).await
}""".split("\n")

TREE = [(0, "src", "dir"), (1, "src/main.rs", "file"), (1, "src/handler.rs", "file"), (1, "src/router.rs", "file"),
        (1, "src/db.rs", "file"), (1, "src/cache.rs", "file"), (1, "src/serialize.rs", "file"),
        (1, "src/middleware.rs", "file"), (0, "benches", "dir"), (1, "benches/latency.rs", "file"),
        (0, "Cargo.toml", "file"), (0, "Cargo.lock", "file"), (0, "flamegraph.svg", "file")]
MAIN = ["mod handler;", "mod router;", "mod db;", "mod cache;", "mod serialize;", "mod middleware;", "",
        "#[tokio::main]", "async fn main() {", "    server::run().await;", "}"]
SLEEP = "    std::thread::sleep(Duration::from_millis({}));"

o = lambda dt, text, col="txt": ["out", dt, text, col]
BENCH_HEAD = [o(0.8, "   Compiling checkout-svc v0.4.2 (/home/muk/checkout-svc)", "ok"),
              ["prog", 26.0, "    Finished `bench` profile [optimized] target(s) in 38.21s", "checkout-svc(bench)"],
              o(0.6, "     Running benches/latency.rs (target/release/deps/latency-9c1f2a7e)", "dim"),
              o(1.5, "Benchmarking latency/handle_request: Warming up for 3.0000 s", "dim"),
              o(7.0, "Benchmarking latency/handle_request: Collecting 100 samples in 12.2 s", "dim")]
OUT = {
    "bench1": BENCH_HEAD + [
        o(9.0, "latency/handle_request  time:   [121.44 ms 121.62 ms 121.83 ms]"),
        o(0.4, "                        change: [+31861% +31906% +31957%] (p = 0.00 < 0.05)", "warn"),
        o(0.4, "                        Performance has regressed.", "err"),
        o(0.4, "                        p50 121.6 ms   p99 127.9 ms   max 130.2 ms", "info")],
    "sla1": [o(1.2, "sla: p99 127.9 ms  <  floor 250 ms", "warn"),
             o(0.5, "responsiveness: still too fast ✗", "err"),
             o(0.4, "  (enterprise customers expect at least 250 ms)", "dim")],
    "bench2": BENCH_HEAD + [
        o(12.0, "latency/handle_request  time:   [388.52 ms 388.91 ms 389.37 ms]"),
        o(0.4, "                        change: [+101722% +101840% +101960%] (p = 0.00 < 0.05)", "warn"),
        o(0.4, "                        Performance has regressed.", "err"),
        o(0.4, "                        p50 388.9 ms   p99 391.2 ms   max 393.0 ms", "info"),
        o(0.4, "                        p99 is 403x the baseline.", "info")],
    "flame": [o(0.8, "   Compiling checkout-svc v0.4.2 (/home/muk/checkout-svc)", "ok"),
              ["prog", 11.0, "    Finished `bench` profile [optimized] target(s) in 12.07s", "checkout-svc(bench)"],
              o(0.6, "[ perf record: Woken up 41 times to write data ]", "dim"),
              o(9.0, "[ perf record: Captured and wrote 9.612 MB perf.data (5,014,880 samples) ]", "dim"),
              o(1.8, "writing flamegraph to \"flamegraph.svg\"", "ok"), ["mark", "flamegraph.svg"]],
    "test": [o(0.6, "   Compiling checkout-svc v0.4.2 (/home/muk/checkout-svc)", "ok"),
             ["prog", 12.0, "    Finished `test` profile [unoptimized + debuginfo] target(s) in 9.84s", "checkout-svc(test)"],
             o(0.5, "     Running unittests src/main.rs (target/debug/deps/checkout_svc-3b7d0c41)", "dim"),
             o(1.5, "running 6 tests", "txt"),
             o(0.6, "test cache::tests::hit_returns_body ... ok", "ok"),
             o(0.5, "test db::tests::fetch_row_roundtrip ... ok", "ok"),
             o(0.5, "test router::tests::unknown_path_404 ... ok", "ok"),
             o(0.9, "test handler::tests::ok_under_load ... ok", "ok"),
             o(0.4, "test result: ok. 6 passed; 0 failed; finished in 2.61s", "ok")],
    "sla2": [o(1.2, "sla: p99 391.2 ms  >=  floor 250 ms", "ok"),
             o(0.6, "responsiveness: enterprise-grade ✓", "ok")],
}
PRE = [("out", "~/checkout-svc $ cargo bench --bench latency", "cmd"),
       ("out", "    Finished `bench` profile [optimized] target(s) in 0.21s", "dim"),
       ("out", "latency/handle_request  time:   [372.40 µs 381.12 µs 390.88 µs]", "txt"),
       ("out", "                        p50 0.38 ms   p99 0.97 ms   max 1.41 ms", "info"),
       ("out", "~/checkout-svc $ cargo xtask sla", "cmd"),
       ("out", "sla: p99 0.97 ms  <  floor 250 ms", "warn"),
       ("out", "responsiveness: suspiciously fast ✗", "err"),
       ("out", "  (customers will not trust a 0.97 ms checkout)", "dim"),
       ("idle", "", "cmd")]
SCRIPT = [
    ["insert", "src/handler.rs", "let started = Instant::now();", SLEEP.format(40), None, True],   # hook: typing at 0.0 s
    ["insert", "src/router.rs", "let path = req.path()", SLEEP.format(40), SLEEP.format(40).replace("Duration", "Duraiton")],
    ["insert", "src/db.rs", "let pool = POOL", SLEEP.format(40)],
    ["run", "cargo bench --bench latency", "bench1"],
    ["wait", 5.0],
    ["run", "cargo xtask sla", "sla1"],
    ["wait", 4.5],
    ["insert", "src/middleware.rs", "let token = req.headers()", SLEEP.format(40)],
    ["retype", "src/handler.rs", "from_millis(40)", "40", "60"],
    ["retype", "src/router.rs", "from_millis(40)", "40", "90"],
    ["retype", "src/db.rs", "from_millis(40)", "40", "120"],
    ["insert", "src/cache.rs", "let hit = CACHE.get", SLEEP.format(40)],
    ["insert", "src/serialize.rs", "let bytes = serde_json", SLEEP.format(40), SLEEP.format(40).replace("sleep", "sleeep")],
    ["run", "cargo test", "test"],
    ["wait", 2.5],
    ["open", "benches/latency.rs", 2.0],
    ["run", "cargo bench --bench latency", "bench2"],
    ["wait", 6.0],
    ["run", "cargo flamegraph --bench latency --reverse", "flame"],
    ["flame"],
    ["run", "cargo xtask sla", "sla2"],
    ["wait", 1.0],
]
spec = {
    "scene": "rustide", "seed": 11, "height": 1000,
    "files": {"src/main.rs": MAIN, "src/handler.rs": HANDLER, "src/router.rs": ROUTER, "src/db.rs": DB,
              "src/cache.rs": CACHE, "src/serialize.rs": SERIALIZE, "src/middleware.rs": MIDDLEWARE,
              "benches/latency.rs": BENCH},
    "tree": TREE, "tree_files": [n for _, n, k in TREE if k == "file"],
    "tabs": ["src/handler.rs", "src/router.rs"], "active": "src/handler.rs",
    "term_pre": PRE, "outputs": OUT, "script": SCRIPT,
    "flame_sleep_share": 0.9873,
    "flame_sleepers": [["router::dispatch", 90], ["db::fetch_row", 120], ["cache::get", 40], ["serialize::json", 40],
                       ["middleware::auth", 40], ["checkout_svc::handler::handle_request", 60]],
    "flame_chain": ["checkout_svc::handler::handle_request", "criterion::bencher::AsyncBencher::iter",
                    "latency::bench_handle_request", "criterion::routine::Function::bench",
                    "criterion::benchmark_group::BenchmarkGroup::bench_function", "latency::main",
                    "std::rt::lang_start", "main", "__libc_start_main", "_start"],
    "flame_others": [["__memmove_avx_unaligned", 0.0061], ["serde_json::ser::format_escaped_str", 0.0038],
                     ["sqlx_core::row::Row::try_get", 0.0028]],
}
spec.update(camera="fixed", fixed_view=[1.0, 870, 750], keys_pitch=0.85)
json.dump(spec, open(sys.argv[1], "w"), indent=1)
