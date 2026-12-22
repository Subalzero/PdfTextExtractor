//! Reading-order decode for PP-DocLayoutV4.
//! Ported from PaddleX 3.8 `inference/models/layout_analysis/utils.py`.

use std::collections::{BTreeMap, HashMap};

/// First cycle found by DFS over `edges`, or None. Adjacency follows the
/// edge insertion order, like the Python dict.
fn find_cycle(n: usize, edges: &[((usize, usize), f32)]) -> Option<Vec<usize>> {
    let mut graph = vec![Vec::new(); n];
    for &((i, j), _) in edges {
        graph[i].push(j);
    }
    let mut visited = vec![false; n];
    let mut on_stack = vec![false; n];

    fn dfs(
        v: usize,
        graph: &[Vec<usize>],
        visited: &mut [bool],
        on_stack: &mut [bool],
        path: &mut Vec<usize>,
    ) -> Option<Vec<usize>> {
        visited[v] = true;
        on_stack[v] = true;
        path.push(v);
        for &u in &graph[v] {
            if !visited[u] {
                if let Some(c) = dfs(u, graph, visited, on_stack, path) {
                    return Some(c);
                }
            } else if on_stack[u] {
                let start = path.iter().position(|&p| p == u).unwrap();
                return Some(path[start..].to_vec());
            }
        }
        path.pop();
        on_stack[v] = false;
        None
    }

    for v in 0..n {
        if !visited[v] {
            let mut path = Vec::new();
            if let Some(c) = dfs(v, &graph, &mut visited, &mut on_stack, &mut path) {
                return Some(c);
            }
        }
    }
    None
}

/// Kahn's algorithm; among ready nodes picks the highest Borda score.
fn topological_sort(n: usize, edges: &[(usize, usize)], rel: &[Vec<f32>]) -> Vec<usize> {
    let mut in_degree = vec![0usize; n];
    let mut graph = vec![Vec::new(); n];
    for &(i, j) in edges {
        graph[i].push(j);
        in_degree[j] += 1;
    }
    let mut candidates: Vec<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();
    let mut result = Vec::with_capacity(n);
    while !candidates.is_empty() {
        let best = if candidates.len() == 1 {
            candidates[0]
        } else {
            let mut best: Option<usize> = None;
            let mut best_score = -1.0f32;
            for &c in &candidates {
                let score: f32 = candidates.iter().filter(|&&o| o != c).map(|&o| rel[c][o]).sum();
                if score > best_score || (score == best_score && best.is_none_or(|b| c < b)) {
                    best_score = score;
                    best = Some(c);
                }
            }
            best.unwrap()
        };
        candidates.retain(|&c| c != best);
        result.push(best);
        for &u in &graph[best] {
            in_degree[u] -= 1;
            if in_degree[u] == 0 {
                candidates.push(u);
            }
        }
    }
    result
}

fn sigmoid(x: f32) -> f32 {
    let e = (-x.abs()).exp();
    if x >= 0.0 { 1.0 / (1.0 + e) } else { e / (1.0 + e) }
}

/// Reading-order rank per element. `roor`/`rel` are N x N row-major.
fn order_single(n: usize, roor: &[f32], rel: &[f32]) -> Vec<usize> {
    // 1. candidate edges where roor > 0, row-major order
    let mut edges: Vec<((usize, usize), f32)> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i != j && roor[i * n + j] > 0.0 {
                edges.push(((i, j), roor[i * n + j]));
            }
        }
    }

    // 2. remove the weakest edge of each cycle until it is a DAG
    while let Some(cycle) = find_cycle(n, &edges) {
        let mut min_idx = None;
        let mut min_conf = 1e8f32;
        for k in 0..cycle.len() {
            let e = (cycle[k], cycle[(k + 1) % cycle.len()]);
            if let Some(idx) = edges.iter().position(|&(p, _)| p == e) {
                if edges[idx].1 < min_conf {
                    min_conf = edges[idx].1;
                    min_idx = Some(idx);
                }
            }
        }
        match min_idx {
            Some(idx) => {
                edges.remove(idx);
            }
            None => break,
        }
    }
    let dag: Vec<(usize, usize)> = edges.iter().map(|&(e, _)| e).collect();

    // 3. connected components (union-find), grouped by root in first-seen order
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for &(i, j) in &dag {
        let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
        if ri != rj {
            parent[ri] = rj;
        }
    }
    let mut comp_of_root: HashMap<usize, usize> = HashMap::new();
    let mut comps: Vec<Vec<usize>> = Vec::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        let ci = *comp_of_root.entry(r).or_insert_with(|| {
            comps.push(Vec::new());
            comps.len() - 1
        });
        comps[ci].push(i);
    }

    // 4. votes = column sums of sigmoid(rel), diagonal zeroed
    let mut rel_s = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                rel_s[i][j] = sigmoid(rel[i * n + j]);
            }
        }
    }
    let votes: Vec<f32> = (0..n).map(|j| (0..n).map(|i| rel_s[i][j]).sum()).collect();

    // 5. topological sort inside each component
    let seqs: Vec<Vec<usize>> = comps
        .iter()
        .map(|comp| {
            if comp.len() == 1 {
                return comp.clone();
            }
            let mut sorted = comp.clone();
            sorted.sort_unstable();
            let old2new: BTreeMap<usize, usize> =
                sorted.iter().enumerate().map(|(k, &o)| (o, k)).collect();
            let local_edges: Vec<(usize, usize)> = dag
                .iter()
                .filter_map(|&(u, v)| Some((*old2new.get(&u)?, *old2new.get(&v)?)))
                .collect();
            let local_rel: Vec<Vec<f32>> =
                sorted.iter().map(|&a| sorted.iter().map(|&b| rel_s[a][b]).collect()).collect();
            topological_sort(sorted.len(), &local_edges, &local_rel)
                .into_iter()
                .map(|k| sorted[k])
                .collect()
        })
        .collect();

    // 6. order components by mean vote (stable, like Python's sort)
    let mut ranked: Vec<(f32, usize)> = comps
        .iter()
        .enumerate()
        .map(|(ci, c)| (c.iter().map(|&v| votes[v]).sum::<f32>() / c.len() as f32, ci))
        .collect();
    ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    // 7. position index
    let mut pos = vec![0usize; n];
    let mut rank = 0;
    for &(_, ci) in &ranked {
        for &v in &seqs[ci] {
            pos[v] = rank;
            rank += 1;
        }
    }
    pos
}

/// Reading-order rank for each kept row.
/// `qi`: query index of each row. `rel`/`roor`: Q x Q row-major logits.
pub fn compute_reading_order(qi: &[i64], q: usize, rel: &[f32], roor: &[f32]) -> Vec<usize> {
    if qi.len() <= 1 {
        return vec![0; qi.len()];
    }
    let mut unique: Vec<i64> = qi.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let m = unique.len();
    let mut sub_roor = vec![0.0f32; m * m];
    let mut sub_rel = vec![0.0f32; m * m];
    for (a, &qa) in unique.iter().enumerate() {
        for (b, &qb) in unique.iter().enumerate() {
            sub_roor[a * m + b] = roor[qa as usize * q + qb as usize];
            sub_rel[a * m + b] = rel[qa as usize * q + qb as usize];
        }
    }
    let pos = order_single(m, &sub_roor, &sub_rel);
    qi.iter().map(|v| pos[unique.binary_search(v).unwrap()]).collect()
}