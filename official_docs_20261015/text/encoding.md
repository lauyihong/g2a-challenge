<!-- source: https://challenge.tower-benchmark.com/docs/encoding/ | fetched 2026-10-15T03:27:24.205Z -->

# Binary encoding

Use binary MessagePack frames, with a 64 MiB maximum per message. The shared codec helpers in the starter kit (../downloads/tower-policy-example.zip) implement the array format:

```
# NumPy arrays use MessagePack extension type 42:
msgpack.ExtType(42, msgpack.packb([
    dtype_string, shape_list, contiguous_array_bytes
], use_bin_type=True))

# Allowed wire dtypes: "|u1", "<f4", "<f8"
# Images use "|u1"; action chunks must use "<f4".
request = unpack(await websocket.recv())
await websocket.send(pack(response))
```

Disable WebSocket compression in the reference setup. Serve raw RGB arrays through the codec; JSON lists, base64 images and JPEG bytes are not the observation format.
