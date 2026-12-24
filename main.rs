// Pinned-revision safetensors header checker.
// Reads only a header (a .json header file, or the header bytes of a
// .safetensors file), never tensor data. A revision counts as pinned
// only when it is exactly 40 hexadecimal characters, so branch names
// and short forms are refused. Counts are derived from shapes and
// checked against data_offsets; category totals must close exactly
// against the stored total. Standard library only.
//
// Usage:
//   header-check --revision <40-hex> --header <file.json>
//   header-check --revision <40-hex> --safetensors <file.safetensors>
// Optional: --expect-total N --expect-tensors N --tokenizer-ids N

use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::Read;
use std::process::exit;

// The parser constructs every variant; some payloads are matched by
// shape only (a metadata value is accepted for being a string, never
// for the contents of a bool or null), so payload fields can be unread.
#[allow(dead_code)]
#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Result<u8, String> {
        self.ws();
        self.b.get(self.i).copied().ok_or_else(|| "unexpected end of JSON".to_string())
    }
    fn expect(&mut self, c: u8) -> Result<(), String> {
        if self.peek()? == c {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("expected {} at byte {}", c as char, self.i))
        }
    }
    fn lit(&mut self, s: &str) -> Result<(), String> {
        if self.b[self.i..].starts_with(s.as_bytes()) {
            self.i += s.len();
            Ok(())
        } else {
            Err(format!("bad literal at byte {}", self.i))
        }
    }
    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let c = *self.b.get(self.i).ok_or("unterminated string")?;
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = *self.b.get(self.i).ok_or("unterminated escape")?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let h = self.hex4()?;
                            if (0xD800..0xDC00).contains(&h) {
                                if self.b[self.i..].starts_with(b"\\u") {
                                    self.i += 2;
                                    let l = self.hex4()?;
                                    if !(0xDC00..0xE000).contains(&l) {
                                        return Err("bad low surrogate".into());
                                    }
                                    let cp = 0x10000 + ((h - 0xD800) << 10) + (l - 0xDC00);
                                    out.push(char::from_u32(cp).ok_or("bad code point")?);
                                } else {
                                    return Err("lone high surrogate".into());
                                }
                            } else {
                                out.push(char::from_u32(h).ok_or("bad code point")?);
                            }
                        }
                        _ => return Err("bad escape".into()),
                    }
                }
                0..=0x1F => return Err("control character in string".into()),
                _ => {
                    // Copy one UTF-8 sequence whole.
                    let start = self.i - 1;
                    let n = if c < 0x80 { 1 } else if c >> 5 == 6 { 2 } else if c >> 4 == 14 { 3 } else { 4 };
                    let end = start + n;
                    let s = std::str::from_utf8(self.b.get(start..end).ok_or("bad UTF-8")?)
                        .map_err(|_| "bad UTF-8".to_string())?;
                    out.push_str(s);
                    self.i = end;
                }
            }
        }
    }
    fn hex4(&mut self) -> Result<u32, String> {
        let s = self.b.get(self.i..self.i + 4).ok_or("short unicode escape")?;
        let s = std::str::from_utf8(s).map_err(|_| "bad unicode escape".to_string())?;
        self.i += 4;
        u32::from_str_radix(s, 16).map_err(|_| "bad unicode escape".to_string())
    }
    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > 64 {
            return Err("JSON nested too deeply".into());
        }
        match self.peek()? {
            b'{' => {
                self.i += 1;
                let mut pairs = Vec::new();
                if self.peek()? == b'}' {
                    self.i += 1;
                    return Ok(Json::Obj(pairs));
                }
                loop {
                    let k = self.string()?;
                    self.expect(b':')?;
                    let v = self.value(depth + 1)?;
                    pairs.push((k, v));
                    match self.peek()? {
                        b',' => self.i += 1,
                        b'}' => {
                            self.i += 1;
                            return Ok(Json::Obj(pairs));
                        }
                        _ => return Err(format!("expected , or }} at byte {}", self.i)),
                    }
                }
            }
            b'[' => {
                self.i += 1;
                let mut items = Vec::new();
                if self.peek()? == b']' {
                    self.i += 1;
                    return Ok(Json::Arr(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    match self.peek()? {
                        b',' => self.i += 1,
                        b']' => {
                            self.i += 1;
                            return Ok(Json::Arr(items));
                        }
                        _ => return Err(format!("expected , or ] at byte {}", self.i)),
                    }
                }
            }
            b'"' => Ok(Json::Str(self.string()?)),
            b't' => {
                self.lit("true")?;
                Ok(Json::Bool(true))
            }
            b'f' => {
                self.lit("false")?;
                Ok(Json::Bool(false))
            }
            b'n' => {
                self.lit("null")?;
                Ok(Json::Null)
            }
            _ => {
                let start = self.i;
                while self.i < self.b.len()
                    && matches!(self.b[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                {
                    self.i += 1;
                }
                if start == self.i {
                    return Err(format!("bad JSON value at byte {}", self.i));
                }
                Ok(Json::Num(String::from_utf8_lossy(&self.b[start..self.i]).into_owned()))
            }
        }
    }
}

fn parse_json(text: &str) -> Result<Json, String> {
    let mut p = Parser { b: text.as_bytes(), i: 0 };
    let v = p.value(0)?;
    p.ws();
    if p.i != p.b.len() {
        return Err(format!("trailing bytes after JSON at byte {}", p.i));
    }
    Ok(v)
}

fn as_u128(v: &Json, what: &str) -> Result<u128, String> {
    match v {
        Json::Num(s) => {
            // Header integers only: no sign, no fraction, no exponent,
            // no leading zero on a longer number.
            if s.is_empty()
                || !s.bytes().all(|c| c.is_ascii_digit())
                || (s.len() > 1 && s.starts_with('0'))
            {
                return Err(format!("{what} is not a plain non-negative integer: {s}"));
            }
            s.parse::<u128>().map_err(|_| format!("{what} is too large: {s}"))
        }
        _ => Err(format!("{what} is not a number")),
    }
}

fn dtype_size(d: &str) -> Option<u128> {
    Some(match d {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" => 8,
        _ => return None,
    })
}

pub fn check_revision(rev: &str) -> Result<String, String> {
    if rev.len() == 40 && rev.bytes().all(|c| c.is_ascii_hexdigit()) {
        Ok(rev.to_ascii_lowercase())
    } else {
        Err(format!(
            "revision is not pinned (need exactly 40 hexadecimal characters): {rev}"
        ))
    }
}

fn category(name: &str) -> &'static str {
    let n = name.to_ascii_lowercase();
    let seg: Vec<&str> = n.split(|c| c == '.' || c == '_' || c == '-').collect();
    if seg.contains(&"mtp") {
        "mtp"
    } else if n.contains("per_layer") || n.contains("engram") || seg.contains(&"ple") {
        "ple_table"
    } else if n.contains("embed_tokens") || n.ends_with("wte.weight") {
        "embedding"
    } else if seg.contains(&"lm") && n.contains("lm_head") {
        "lm_head"
    } else if seg.contains(&"experts") || seg.contains(&"expert") {
        "experts"
    } else {
        "other"
    }
}

#[derive(Debug)]
pub struct Report {
    pub revision: String,
    pub tensors: usize,
    pub total: u128,
    pub data_bytes: u128,
    pub gap_bytes: u128,
    pub by_category: BTreeMap<&'static str, u128>,
}

pub fn check_header(
    text: &str,
    revision: &str,
    expect_total: Option<u128>,
    expect_tensors: Option<usize>,
    tokenizer_ids: Option<u128>,
) -> Result<Report, String> {
    let revision = check_revision(revision)?;
    let top = match parse_json(text)? {
        Json::Obj(p) => p,
        _ => return Err("header top level is not an object".into()),
    };
    let mut seen = std::collections::BTreeSet::new();
    let mut tensors = 0usize;
    let mut total: u128 = 0;
    let mut by_category: BTreeMap<&'static str, u128> = BTreeMap::new();
    let mut spans: Vec<(u128, u128, String)> = Vec::new();
    let mut embedding_rows: Vec<(String, u128)> = Vec::new();

    for (name, v) in &top {
        if !seen.insert(name.clone()) {
            return Err(format!("duplicate header key: {name}"));
        }
        if name == "__metadata__" {
            match v {
                Json::Obj(pairs) => {
                    let mut keys = std::collections::BTreeSet::new();
                    for (k, mv) in pairs {
                        if !keys.insert(k.clone()) {
                            return Err(format!("duplicate metadata key: {k}"));
                        }
                        if !matches!(mv, Json::Str(_)) {
                            return Err(format!("metadata value for {k} is not a string"));
                        }
                    }
                }
                _ => return Err("__metadata__ is not an object".into()),
            }
            continue;
        }
        let fields = match v {
            Json::Obj(p) => p,
            _ => return Err(format!("tensor {name} is not an object")),
        };
        let mut dtype = None;
        let mut shape = None;
        let mut offsets = None;
        for (k, fv) in fields {
            let slot = match k.as_str() {
                "dtype" => &mut dtype,
                "shape" => &mut shape,
                "data_offsets" => &mut offsets,
                other => return Err(format!("tensor {name} has unknown field {other}")),
            };
            if slot.is_some() {
                return Err(format!("tensor {name} repeats field {k}"));
            }
            *slot = Some(fv.clone());
        }
        let dtype = match dtype {
            Some(Json::Str(s)) => s,
            _ => return Err(format!("tensor {name} has no string dtype")),
        };
        let size = dtype_size(&dtype)
            .ok_or_else(|| format!("tensor {name} has unknown dtype {dtype}"))?;
        let dims: Vec<u128> = match shape {
            Some(Json::Arr(items)) => items
                .iter()
                .map(|d| as_u128(d, &format!("shape entry of {name}")))
                .collect::<Result<_, _>>()?,
            _ => return Err(format!("tensor {name} has no shape array")),
        };
        let (begin, end) = match offsets {
            Some(Json::Arr(items)) if items.len() == 2 => (
                as_u128(&items[0], &format!("offset begin of {name}"))?,
                as_u128(&items[1], &format!("offset end of {name}"))?,
            ),
            _ => return Err(format!("tensor {name} data_offsets is not a pair")),
        };
        if end < begin {
            return Err(format!("tensor {name} offsets run backward: {begin}..{end}"));
        }
        let mut elements: u128 = 1;
        for d in &dims {
            elements = elements
                .checked_mul(*d)
                .ok_or_else(|| format!("tensor {name} shape overflows u128"))?;
        }
        let want = elements
            .checked_mul(size)
            .ok_or_else(|| format!("tensor {name} byte count overflows u128"))?;
        if end - begin != want {
            return Err(format!(
                "tensor {name}: offsets span {} bytes, shape and dtype need {want}",
                end - begin
            ));
        }
        tensors += 1;
        total = total.checked_add(elements).ok_or("stored total overflows u128")?;
        let cat = category(name);
        *by_category.entry(cat).or_insert(0) += elements;
        if cat == "embedding" {
            if dims.len() != 2 {
                return Err(format!("embedding {name} is not two-dimensional"));
            }
            embedding_rows.push((name.clone(), dims[0]));
        }
        if end > begin {
            spans.push((begin, end, name.clone()));
        }
    }
    if tensors == 0 {
        return Err("header holds no tensors".into());
    }
    spans.sort();
    let mut gap_bytes: u128 = 0;
    let mut data_bytes: u128 = 0;
    let mut prev: Option<(u128, u128, String)> = None;
    for s in spans {
        if let Some(p) = &prev {
            if s.0 < p.1 {
                return Err(format!("tensors {} and {} overlap in data_offsets", p.2, s.2));
            }
            gap_bytes += s.0 - p.1;
        } else if s.0 > 0 {
            gap_bytes += s.0;
        }
        data_bytes += s.1 - s.0;
        prev = Some(s);
    }
    let closed: u128 = by_category.values().sum();
    if closed != total {
        return Err(format!("category totals {closed} do not close against stored total {total}"));
    }
    if let Some(n) = expect_total {
        if n != total {
            return Err(format!("stored total {total} does not match expected {n}"));
        }
    }
    if let Some(n) = expect_tensors {
        if n != tensors {
            return Err(format!("tensor count {tensors} does not match expected {n}"));
        }
    }
    if let Some(ids) = tokenizer_ids {
        if embedding_rows.is_empty() {
            return Err("tokenizer id count given, yet no embedding tensor was found".into());
        }
        for (name, rows) in &embedding_rows {
            if *rows != ids {
                return Err(format!(
                    "embedding {name} has {rows} rows, tokenizer id count is {ids}"
                ));
            }
        }
    }
    Ok(Report { revision, tensors, total, data_bytes, gap_bytes, by_category })
}

fn read_safetensors_header(path: &str) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(|e| format!("cannot read header length: {e}"))?;
    let n = u64::from_le_bytes(len);
    if n == 0 || n > 100_000_000 {
        return Err(format!("header length {n} is outside the accepted bound"));
    }
    let mut buf = vec![0u8; n as usize];
    f.read_exact(&mut buf).map_err(|e| format!("header bytes are short: {e}"))?;
    String::from_utf8(buf).map_err(|_| "header is not UTF-8".to_string())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut revision = None;
    let mut header = None;
    let mut safetensors = None;
    let mut expect_total = None;
    let mut expect_tensors = None;
    let mut tokenizer_ids = None;
    let mut i = 0;
    let num = |s: &str, what: &str| -> u128 {
        s.parse::<u128>().unwrap_or_else(|_| {
            eprintln!("{what} needs a non-negative integer, got {s}");
            exit(2);
        })
    };
    while i < args.len() {
        let a = args[i].as_str();
        let v = args.get(i + 1).cloned().unwrap_or_else(|| {
            eprintln!("{a} needs a value");
            exit(2);
        });
        match a {
            "--revision" => revision = Some(v),
            "--header" => header = Some(v),
            "--safetensors" => safetensors = Some(v),
            "--expect-total" => expect_total = Some(num(&v, a)),
            "--expect-tensors" => expect_tensors = Some(num(&v, a) as usize),
            "--tokenizer-ids" => tokenizer_ids = Some(num(&v, a)),
            other => {
                eprintln!("unknown argument {other}");
                exit(2);
            }
        }
        i += 2;
    }
    let revision = revision.unwrap_or_else(|| {
        eprintln!("--revision is required");
        exit(2);
    });
    let text = match (header, safetensors) {
        (Some(p), None) => std::fs::read_to_string(&p)
            .unwrap_or_else(|e| { eprintln!("cannot read {p}: {e}"); exit(2); }),
        (None, Some(p)) => read_safetensors_header(&p)
            .unwrap_or_else(|e| { eprintln!("FAIL {e}"); exit(1); }),
        _ => {
            eprintln!("give exactly one of --header or --safetensors");
            exit(2);
        }
    };
    match check_header(&text, &revision, expect_total, expect_tensors, tokenizer_ids) {
        Ok(r) => {
            println!("revision {}", r.revision);
            println!("tensors {}", r.tensors);
            println!("stored_total {}", r.total);
            for (k, v) in &r.by_category {
                println!("category {k} {v}");
            }
            println!("data_bytes {}", r.data_bytes);
            println!("gap_bytes {}", r.gap_bytes);
            println!("PASS");
        }
        Err(e) => {
            eprintln!("FAIL {e}");
            exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const REV: &str = "0123456789abcdef0123456789abcdef01234567";
    // embedding 10x4 BF16 (80B), expert 4x4 F32 (64B), mtp 2x4 BF16 (16B),
    // lm_head 10x4 BF16 (80B), scalar F32 (4B). Total 40+16+8+40+1 = 105.
    const GOOD: &str = r#"{"__metadata__":{"format":"pt"},
      "model.embed_tokens.weight":{"dtype":"BF16","shape":[10,4],"data_offsets":[0,80]},
      "model.layers.0.mlp.experts.0.gate":{"dtype":"F32","shape":[4,4],"data_offsets":[80,144]},
      "mtp.layers.0.weight":{"dtype":"BF16","shape":[2,4],"data_offsets":[144,160]},
      "lm_head.weight":{"dtype":"BF16","shape":[10,4],"data_offsets":[160,240]},
      "scale":{"dtype":"F32","shape":[],"data_offsets":[240,244]}}"#;

    fn ok(text: &str) -> Report {
        check_header(text, REV, None, None, None).expect("should pass")
    }
    fn bad(text: &str) -> String {
        check_header(text, REV, None, None, None).expect_err("should fail")
    }

    #[test]
    fn good_header_closes() {
        let r = ok(GOOD);
        assert_eq!(r.tensors, 5);
        assert_eq!(r.total, 105);
        assert_eq!(r.by_category["embedding"], 40);
        assert_eq!(r.by_category["experts"], 16);
        assert_eq!(r.by_category["mtp"], 8);
        assert_eq!(r.by_category["lm_head"], 40);
        assert_eq!(r.by_category["other"], 1);
        assert_eq!(r.data_bytes, 244);
        assert_eq!(r.gap_bytes, 0);
    }
    #[test]
    fn branch_names_are_not_pinned() {
        for rev in ["main", "HEAD", "latest", "0123456", ""] {
            assert!(check_header(GOOD, rev, None, None, None).is_err(), "{rev}");
        }
    }
    #[test]
    fn pinned_lookalikes_refused() {
        // 40 hex plus one more character, 39 hex, non-hex inside, spaces.
        for rev in [
            "0123456789abcdef0123456789abcdef012345678",
            "0123456789abcdef0123456789abcdef0123456",
            "0123456789abcdef0123456789abcdef0123456g",
            " 0123456789abcdef0123456789abcdef01234567",
        ] {
            assert!(check_revision(rev).is_err(), "{rev}");
        }
        assert_eq!(check_revision(&REV.to_uppercase()).unwrap(), REV);
    }
    #[test]
    fn duplicate_tensor_key_refused() {
        let t = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},
                    "a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#;
        assert!(bad(t).contains("duplicate"));
    }
    #[test]
    fn duplicate_field_refused() {
        let t = r#"{"a":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        assert!(bad(t).contains("repeats field"));
    }
    #[test]
    fn offset_span_must_match_shape() {
        let t = GOOD.replace("[0,80]", "[0,78]");
        assert!(bad(&t).contains("need 80"));
    }
    #[test]
    fn overlap_refused_gap_reported() {
        let t = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},
                    "b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        assert!(bad(t).contains("overlap"));
        let g = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,16]},
                    "b":{"dtype":"F32","shape":[2],"data_offsets":[20,28]}}"#;
        assert_eq!(ok(g).gap_bytes, 12);
    }
    #[test]
    fn unknown_dtype_and_extra_field_refused() {
        assert!(bad(&GOOD.replace("BF16", "BF17")).contains("unknown dtype"));
        let t = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"note":"x"}}"#;
        assert!(bad(t).contains("unknown field"));
    }
    #[test]
    fn non_integer_shapes_refused() {
        for shape in ["[1.0]", "[-1]", "[1e3]", "[01]", "[\"1\"]", "[null]"] {
            let t = format!(r#"{{"a":{{"dtype":"F32","shape":{shape},"data_offsets":[0,4]}}}}"#);
            assert!(check_header(&t, REV, None, None, None).is_err(), "{shape}");
        }
    }
    #[test]
    fn expectations_and_tokenizer_checked() {
        assert!(check_header(GOOD, REV, Some(105), Some(5), Some(10)).is_ok());
        assert!(check_header(GOOD, REV, Some(104), None, None).is_err());
        assert!(check_header(GOOD, REV, None, Some(4), None).is_err());
        assert!(check_header(GOOD, REV, None, None, Some(11)).is_err());
        let no_emb = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        assert!(check_header(no_emb, REV, None, None, Some(10)).is_err());
    }
    #[test]
    fn metadata_and_trailing_and_empty_refused() {
        assert!(bad(r#"{"__metadata__":{"n":3},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#)
            .contains("not a string"));
        assert!(bad(&format!("{GOOD} extra")).contains("trailing"));
        assert!(bad(r#"{"__metadata__":{"format":"pt"}}"#).contains("no tensors"));
    }
    #[test]
    fn zero_size_and_scalar_and_overflow() {
        let t = r#"{"a":{"dtype":"F32","shape":[0,4],"data_offsets":[0,0]},
                    "b":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}"#;
        let r = ok(t);
        assert_eq!(r.total, 1);
        let big = r#"{"a":{"dtype":"F64","shape":[340282366920938463463374607431768211455,2],"data_offsets":[0,8]}}"#;
        assert!(bad(big).contains("overflow"));
    }
    #[test]
    fn mtp_embedding_stays_in_mtp() {
        // Name-shape guard: an MTP embedding must not swell the embedding row.
        let t = r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[10,4],"data_offsets":[0,80]},
                    "mtp.embed_tokens.weight":{"dtype":"BF16","shape":[10,4],"data_offsets":[80,160]}}"#;
        let r = check_header(t, REV, None, None, Some(10)).unwrap();
        assert_eq!(r.by_category["embedding"], 40);
        assert_eq!(r.by_category["mtp"], 40);
    }
    #[test]
    fn ple_table_stays_apart_from_embedding() {
        // The 111 ground: a large per-layer lookup table must never be
        // read as token embedding, and its rows are not tokenizer ids.
        let t = r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[10,4],"data_offsets":[0,80]},
                    "model.per_layer_token_embd.weight":{"dtype":"BF16","shape":[1000,4],"data_offsets":[80,8080]}}"#;
        let r = check_header(t, REV, None, None, Some(10)).unwrap();
        assert_eq!(r.by_category["embedding"], 40);
        assert_eq!(r.by_category["ple_table"], 4000);
        assert_eq!(r.total, 4040);
    }
    #[test]
    fn backward_offsets_and_bad_pair_refused() {
        assert!(bad(r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#).contains("backward"));
        assert!(bad(r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0]}}"#).contains("pair"));
    }
}
