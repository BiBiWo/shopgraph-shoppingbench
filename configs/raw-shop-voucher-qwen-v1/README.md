# Qwen raw Shop/Voucher collection v1

Each config collects 20 tasks with the official ShoppingBench synthesizer.
Collection is append-only and resumable. The launch environment sets a 30-second
request timeout and disables hidden SDK retries so failed requests are logged and
the batch proceeds to the next item.
