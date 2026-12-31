//! The attention oracle with every sum through [`fsum`] and every item on its own: the plain
//! statement of the value and its bound, which [`attention`](super::attention) must give bit for
//! bit.
use super::super::par_map;
use super::*;

pub(super) fn by_fsum(
    a: &Attention,
    q: &[f64],
    k: &[&[f64]],
    v: &[&[f64]],
    marks: Option<&[&[f64]]>,
) -> Result<Value, String> {
    let (d, hq, hk) = (a.dim, a.heads, a.kv_heads);
    if d == 0 || hk == 0 || !hq.is_multiple_of(hk) || q.len() != a.places * hq * d {
        return Err(format!(
            "{} query elements, {} places of {hq} heads of {d} ({hk} KV heads)",
            q.len(),
            a.places
        ));
    }
    if k.len() != v.len() || marks.is_some_and(|m| m.len() != k.len()) || a.skip != marks.is_some()
    {
        return Err(format!(
            "{} K members, {} V members, marks {:?}",
            k.len(),
            v.len(),
            marks.map(<[_]>::len)
        ));
    }
    // Every key place: (member, row within it).
    let row = hk * d;
    let mut places: Vec<(usize, usize)> = Vec::new();
    for (m, (km, vm)) in k.iter().zip(v).enumerate() {
        if km.len() != a.places * row || vm.len() != a.places * row {
            return Err(format!(
                "member {m}: K of {} and V of {} elements, the words fix {}",
                km.len(),
                vm.len(),
                a.places * row
            ));
        }
        let n = a.places;
        if marks.is_some_and(|mk| mk[m].len() != n) {
            return Err(format!(
                "member {m}: {n} places, marks for a different count"
            ));
        }
        places.extend((0..n).map(|r| (m, r)));
    }
    let total = places.len();
    if k.is_empty() {
        return Err("no K member: no key place".into());
    }
    if !exact_products(q, q) || k.iter().any(|km| !exact_products(km, km)) {
        return Err(
            "a query or key value past 26 significant bits (score products would round)".into(),
        );
    }
    let seen = |t: usize| marks.is_none_or(|mk| mk[places[t].0][places[t].1] != 0.0);
    let key = |t: usize, kh: usize| {
        let (m, r) = places[t];
        &k[m][r * row + kh * d..r * row + (kh + 1) * d]
    };
    let val = |t: usize, kh: usize, c: usize| v[places[t].0][places[t].1 * row + kh * d + c];
    let scale = 1.0 / (a.divisor as f64).sqrt();
    let group = hq / hk;
    let keys_of = |r: usize| -> Vec<usize> {
        let (lo, hi) = a.mask.range(total - a.places + r, total);
        (lo..hi).filter(|&t| seen(t)).collect()
    };
    // The op has no value at all when any query sees no key place (a causal mask over left padding
    // would).
    if let Some(r) = (0..a.places).find(|&r| keys_of(r).is_empty()) {
        return Err(format!("query {r} sees no key place: the op has no value"));
    }
    let head = |item: usize| -> (Vec<f64>, Vec<f64>) {
        let (r, h) = (item / hq, item % hq);
        let kh = h / group;
        let keys = keys_of(r);
        let qv = &q[item * d..(item + 1) * d];
        // The exact difference of two scores' dot products, correctly rounded.
        let diff = |t: usize, m: usize| {
            let pos = qv.iter().zip(key(t, kh)).map(|(x, y)| x * y);
            fsum(pos.chain(qv.iter().zip(key(m, kh)).map(|(x, y)| -(x * y)))).0
        };
        let best = keys
            .iter()
            .skip(1)
            .fold(keys[0], |m, &t| if diff(t, m) > 0.0 { t } else { m });
        // Each weight and its absolute error: `w rho` plus 2 smallest subnormals; a weight that
        // underflowed to 0 is below one subnormal in the reals too (its exponent stays below -745
        // within its 4 U).
        let (mut w, mut ew) = (
            Vec::with_capacity(keys.len()),
            Vec::with_capacity(keys.len()),
        );
        for &t in &keys {
            let x = scale * diff(t, best);
            let wt = x.exp();
            let rho = (4.0 * U * x.abs()).exp_m1() + 2.1 * U;
            w.push(wt);
            ew.push(if wt == 0.0 {
                2.0 * TINY
            } else {
                wt * rho + 2.0 * TINY
            });
        }
        let (z, _) = fsum(w.iter().copied());
        let dz = fsum(ew.iter().copied()).0 * (1.0 + 4.0 * U) + U * z;
        let (mut out, mut bound) = (Vec::with_capacity(d), Vec::with_capacity(d));
        for c in 0..d {
            let (n, _) = fsum(keys.iter().zip(&w).map(|(&t, wt)| wt * val(t, kh, c)));
            let dn = fsum(
                keys.iter()
                    .enumerate()
                    .map(|(i, &t)| val(t, kh, c).abs() * (ew[i] + U * w[i]) + TINY),
            )
            .0 * (1.0 + 4.0 * U)
                + U * n.abs();
            let o = n / z;
            out.push(o);
            bound.push(((dn + o.abs() * dz) / z + U * o.abs()) * (1.0 + 2f64.powi(-20)));
        }
        (out, bound)
    };
    let per = par_map(a.places * hq, total * d * 3, &head);
    let (mut values, mut bounds) = (Vec::with_capacity(q.len()), Vec::with_capacity(q.len()));
    for (o, b) in per {
        values.extend(o);
        bounds.extend(b);
    }
    Ok(Value::of(values, bounds))
}
