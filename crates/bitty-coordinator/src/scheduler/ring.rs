//! The order of the ring. Every token goes from the leader through the nodes one after the
//! other and back, so the time of a pass holds one trip for every pair of neighbours. The
//! plan orders the nodes by how far each one is from the leader; two far machines can still
//! be far from each other, and the trip between them was seen to cost more than all the
//! layers (two home PCs in different countries, through a relay: 250 to 370 ms one way).
//! With the round trips the nodes measure to each other, the order with the shortest trips
//! is found here.

use bitty_protocol::{HardwareProfile, NodeId, Quantization};
use std::collections::HashMap;

/// A new order is worth the layers it moves only when it saves at least this share of the
/// trips of the ring...
const WORTH_SHARE: f64 = 0.2;
/// ...and at least this much for every pass.
const WORTH_MS: f64 = 30.0;
/// Past this many nodes after the first, every order is not tried: 7! is 5040 orders.
const MAX_PERMUTED: usize = 7;

/// The round trips between workers, as the one that hands the token on measured them. The
/// two directions of a pair are kept apart: iroh can reach a machine straight from one end
/// and only through a relay from the other (two home PCs measured 92 ms one way and 287 ms
/// the other).
#[derive(Clone, Debug, Default)]
pub struct RingLinks {
    pairs: HashMap<(NodeId, NodeId), f64>,
}

impl RingLinks {
    /// What `from` measured to `to`.
    pub fn note(&mut self, from: &NodeId, to: &NodeId, rtt_ms: f64) {
        if from == to || !rtt_ms.is_finite() || rtt_ms <= 0.0 {
            return;
        }
        self.pairs.insert((from.clone(), to.clone()), rtt_ms);
    }

    /// The pairs measured, shortest first, for a log.
    pub fn describe(&self) -> String {
        let mut pairs = self.pairs.iter().collect::<Vec<_>>();
        pairs.sort_by(|a, b| a.1.total_cmp(b.1));
        if pairs.is_empty() {
            return "none measured yet".into();
        }
        pairs
            .iter()
            .map(|((a, b), rtt)| format!("{} to {} {rtt:.0} ms", a.0, b.0))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The round trip of the hand-over from `a` to `b`, as `a` measured it. A node the leader
    /// reaches without iroh is on the leader's own machine (or beside it): between it and
    /// another node, the trip is the one of that node to the leader.
    fn between(&self, a: &HardwareProfile, b: &HardwareProfile) -> Option<f64> {
        if beside_the_leader(a) {
            return Some(b.network_rtt_ms);
        }
        if beside_the_leader(b) {
            return Some(a.network_rtt_ms);
        }
        self.pairs
            .get(&(a.node_id.clone(), b.node_id.clone()))
            .copied()
    }
}

fn beside_the_leader(node: &HardwareProfile) -> bool {
    !node.worker_endpoint.starts_with("iroh://")
}

/// The round trips of one pass through `order`: from the leader to the first node, between
/// neighbours, and from the last back to the leader, which holds the head. `None` when a
/// pair was not measured.
pub fn ring_trips_ms(order: &[&HardwareProfile], links: &RingLinks) -> Option<f64> {
    let (first, last) = (order.first()?, order.last()?);
    let mut total = first.network_rtt_ms + last.network_rtt_ms;
    for pair in order.windows(2) {
        total += links.between(pair[0], pair[1])?;
    }
    Some(total)
}

/// A shorter order of the ring for `ranges`, with the trips of a pass before and after, in
/// round-trip milliseconds. Each node keeps its count of layers and its quantization; the
/// first range stays first, as it holds the layers that read the token ids. `None` when
/// the present order is the shortest, when no order saves enough to be worth the layers it
/// moves, or when a link was not measured yet.
#[allow(clippy::type_complexity)]
pub fn shorter_ring(
    ranges: &[(NodeId, u32, u32, Quantization)],
    profiles: &[HardwareProfile],
    links: &RingLinks,
) -> Option<(Vec<(NodeId, u32, u32, Quantization)>, f64, f64)> {
    if ranges.len() < 3 || ranges.len() - 1 > MAX_PERMUTED {
        return None;
    }
    let profile = |node: &NodeId| profiles.iter().find(|profile| &profile.node_id == node);
    let nodes = ranges
        .iter()
        .map(|(node, _, _, _)| profile(node))
        .collect::<Option<Vec<_>>>()?;
    let now = ring_trips_ms(&nodes, links)?;

    let mut rest = (1..nodes.len()).collect::<Vec<_>>();
    let mut best: Option<(f64, Vec<usize>)> = None;
    permute(&mut rest, 0, &mut |order| {
        let ring = std::iter::once(nodes[0])
            .chain(order.iter().map(|&index| nodes[index]))
            .collect::<Vec<_>>();
        if let Some(trips) = ring_trips_ms(&ring, links) {
            if best.as_ref().is_none_or(|(shortest, _)| trips < *shortest) {
                best = Some((trips, order.to_vec()));
            }
        }
    });
    let (shortest, order) = best?;
    if now - shortest < WORTH_MS.max(now * WORTH_SHARE) {
        return None;
    }

    let mut cursor = 0;
    let reordered = std::iter::once(0)
        .chain(order)
        .map(|index| {
            let (node, start, end, quantization) = &ranges[index];
            let begin = cursor;
            cursor += end - start;
            (node.clone(), begin, cursor, *quantization)
        })
        .collect();
    Some((reordered, now, shortest))
}

fn permute(items: &mut [usize], from: usize, visit: &mut impl FnMut(&[usize])) {
    if from == items.len() {
        visit(items);
        return;
    }
    for index in from..items.len() {
        items.swap(from, index);
        permute(items, from + 1, visit);
        items.swap(from, index);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(name: &str, rtt_ms: f64, iroh: bool) -> HardwareProfile {
        HardwareProfile {
            node_id: NodeId::new(name),
            cpu_tflops: 1.0,
            gpu_tflops: 0.0,
            memory_gb: 16.0,
            memory_bandwidth_gbps: 20.0,
            disk_bandwidth_mbps: 500.0,
            network_rtt_ms: rtt_ms,
            uplink_mbps: 100.0,
            os: "linux".into(),
            tier: bitty_protocol::NodeTier::C,
            ram_mb: 16 * 1024,
            available_ram_mb: 0,
            free_disk_mb: 0,
            build: String::new(),
            vram_mb: 0,
            architecture: "x86_64".into(),
            gpus: Vec::new(),
            os_reclaim_score: 0.0,
            worker_endpoint: if iroh {
                format!("iroh://{name}")
            } else {
                "127.0.0.1:50061".into()
            },
            model_path: String::new(),
            backend_type: "cpu".into(),
            layer_eligible: true,
            max_layers: u32::MAX,
        }
    }

    fn id(name: &str) -> NodeId {
        NodeId::new(name)
    }

    /// The ring of the measures of 2026-12-14: the leader, a PC on its network, and two PCs
    /// far away; the one reaches the other only through a relay, the other way is short.
    fn home_ring() -> (
        Vec<(NodeId, u32, u32, Quantization)>,
        Vec<HardwareProfile>,
        RingLinks,
    ) {
        let profiles = vec![
            node("leader", 0.5, false),
            node("lan", 4.0, true),
            node("far-a", 80.0, true),
            node("far-b", 90.0, true),
        ];
        let ranges = vec![
            (id("leader"), 0, 26, Quantization::Fp16),
            (id("lan"), 26, 29, Quantization::Q3),
            (id("far-a"), 29, 37, Quantization::Q2),
            (id("far-b"), 37, 40, Quantization::Q2),
        ];
        let mut links = RingLinks::default();
        for (from, to, rtt_ms) in [
            ("lan", "far-a", 140.0),
            ("far-a", "lan", 140.0),
            ("lan", "far-b", 200.0),
            ("far-b", "lan", 200.0),
            ("far-a", "far-b", 600.0),
            ("far-b", "far-a", 100.0),
        ] {
            links.note(&id(from), &id(to), rtt_ms);
        }
        (ranges, profiles, links)
    }

    fn names(ranges: &[(NodeId, u32, u32, Quantization)]) -> Vec<&str> {
        ranges
            .iter()
            .map(|(node, _, _, _)| node.0.as_str())
            .collect()
    }

    #[test]
    fn the_slow_direction_of_a_pair_is_avoided() {
        let (ranges, profiles, links) = home_ring();
        let (reordered, now, shortest) = shorter_ring(&ranges, &profiles, &links).unwrap();
        // leader to lan 4, lan to far-a 140, far-a to far-b 600, back 90
        assert_eq!(now, 0.5 + 4.0 + 140.0 + 600.0 + 90.0);
        // far-b hands over to far-a the short way, then far-a to lan, lan back to the leader
        assert_eq!(names(&reordered), ["leader", "far-b", "far-a", "lan"]);
        assert_eq!(shortest, 0.5 + 90.0 + 100.0 + 140.0 + 4.0);
        // every node keeps its count of layers and its quantization, and the ranges follow
        let mut cursor = 0;
        for (node, start, end, quantization) in &reordered {
            let (_, old_start, old_end, old_quantization) =
                ranges.iter().find(|(old, _, _, _)| old == node).unwrap();
            assert_eq!(end - start, old_end - old_start);
            assert_eq!(quantization, old_quantization);
            assert_eq!(*start, cursor);
            cursor = *end;
        }
        assert_eq!(cursor, 40);
    }

    #[test]
    fn the_shortest_order_is_left_as_it_is() {
        let (ranges, profiles, links) = home_ring();
        let (reordered, _, _) = shorter_ring(&ranges, &profiles, &links).unwrap();
        assert!(shorter_ring(&reordered, &profiles, &links).is_none());
    }

    #[test]
    fn a_link_not_measured_moves_nothing() {
        let (ranges, profiles, _) = home_ring();
        let mut links = RingLinks::default();
        links.note(&id("lan"), &id("far-a"), 140.0);
        assert!(shorter_ring(&ranges, &profiles, &links).is_none());
    }

    #[test]
    fn a_small_saving_moves_nothing() {
        let (ranges, profiles, _) = home_ring();
        let mut links = RingLinks::default();
        for from in ["lan", "far-a", "far-b"] {
            for to in ["lan", "far-a", "far-b"] {
                links.note(&id(from), &id(to), 100.0);
            }
        }
        links.note(&id("far-a"), &id("far-b"), 110.0);
        assert!(shorter_ring(&ranges, &profiles, &links).is_none());
    }
}
