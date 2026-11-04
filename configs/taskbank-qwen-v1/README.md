# Qwen task bank v1

This version collects 400 raw tasks each for Product, Voucher, and Shop.
`scripts/collect_taskbank_qwen_v1.sh` runs them serially with 8-second request
spacing, 30-second request timeouts, and append-only resume. Source metadata is
captured by this versioned config and run directory; raw rows are official
ShoppingBench synthesis output.
