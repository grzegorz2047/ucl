#![cfg(feature = "t-d3d12x-real")]
use super::*;

#[test]
fn cached_hot_methods_keep_one_nonzero_slot_across_interface_versions() {
    let families: [(&str, &[&str]); 5] = [
        (
            "ID3D12GraphicsCommandList",
            &[
                "Close",
                "Reset",
                "ClearState",
                "DrawInstanced",
                "DrawIndexedInstanced",
                "SetPipelineState",
                "OMSetRenderTargets",
                "ClearRenderTargetView",
                "ExecuteIndirect",
            ],
        ),
        ("ID3D12Resource", &["Map", "Unmap", "WriteToSubresource"]),
        ("ID3D12CommandQueue", &["ExecuteCommandLists"]),
        ("ID3D12CommandAllocator", &["Reset"]),
        ("ID3D12Fence", &["Signal"]),
    ];
    for (base, methods) in families {
        let versions = layout::chain(base);
        assert!(!versions.is_empty(), "{base}");
        for method in methods {
            let slots: BTreeSet<_> = versions.iter().filter_map(|iface| layout::slot(iface, method)).collect();
            assert_eq!(slots.len(), 1, "{base}::{method} at {slots:?}");
            assert_ne!(slots.first(), Some(&0), "slot zero is the cache's empty value");
        }
    }
}
