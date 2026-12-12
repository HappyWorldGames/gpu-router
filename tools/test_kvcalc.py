import io
import os
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(__file__))
import kvcalc  # noqa: E402


# ---- минимальный писатель GGUF для тестов ----
def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def kv(key, typ, val):
    if typ == "u32":
        return _s(key) + struct.pack("<II", 4, val)
    if typ == "str":
        return _s(key) + struct.pack("<I", 8) + _s(val)
    if typ == "f32":
        return _s(key) + struct.pack("<If", 6, val)
    if typ == "arr_bool":
        return _s(key) + struct.pack("<IIQ", 9, 7, len(val)) + bytes(1 if v else 0 for v in val)
    if typ == "arr_i32":
        return _s(key) + struct.pack("<IIQ", 9, 5, len(val)) + struct.pack("<%di" % len(val), *val)
    if typ == "arr_str":
        return _s(key) + struct.pack("<IIQ", 9, 8, len(val)) + b"".join(_s(v) for v in val)
    raise ValueError(typ)


def write_gguf(path, entries):
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)))
        for e in entries:
            f.write(e)


def llama3_8b():
    return [
        kv("general.architecture", "str", "llama"),
        kv("llama.block_count", "u32", 32), kv("llama.embedding_length", "u32", 4096),
        kv("llama.attention.head_count", "u32", 32), kv("llama.attention.head_count_kv", "u32", 8),
    ]


def swift_27b():  # метаданные из вывода пользователя (Qwen3.5-подобная гибридная модель)
    rec = [(i % 4 != 3) for i in range(64)] + [False]
    return [
        kv("general.architecture", "str", "qwen35"),
        kv("tokenizer.ggml.tokens", "arr_str", ["tok%d" % i for i in range(2000)]),  # длинный массив строк пропускается
        kv("qwen35.block_count", "u32", 65), kv("qwen35.embedding_length", "u32", 5120),
        kv("qwen35.attention.head_count", "u32", 24), kv("qwen35.attention.head_count_kv", "u32", 4),
        kv("qwen35.attention.key_length", "u32", 256), kv("qwen35.attention.value_length", "u32", 256),
        kv("qwen35.nextn_predict_layers", "u32", 1),
        kv("qwen35.ssm.conv_kernel", "u32", 4), kv("qwen35.ssm.state_size", "u32", 128),
        kv("qwen35.ssm.group_count", "u32", 16), kv("qwen35.ssm.time_step_rank", "u32", 48),
        kv("qwen35.ssm.inner_size", "u32", 6144),
        kv("qwen35.attention.recurrent_layers", "arr_bool", rec), kv("qwen35.full_attention_interval", "u32", 4),
    ]


def gemma4_12b():  # метаданные из вывода пользователя
    return [
        kv("general.architecture", "str", "gemma4"),
        kv("gemma4.block_count", "u32", 48), kv("gemma4.embedding_length", "u32", 3840),
        kv("gemma4.attention.head_count", "u32", 16),
        kv("gemma4.attention.head_count_kv", "arr_i32", [8, 8, 8, 8, 8, 1] * 8),
        kv("gemma4.attention.key_length", "u32", 512), kv("gemma4.attention.value_length", "u32", 512),
        kv("gemma4.attention.sliding_window", "u32", 1024),
        kv("gemma4.attention.shared_kv_layers", "u32", 0),
        kv("gemma4.attention.sliding_window_pattern", "arr_bool", [True] * 5 + [False] * 1 + ([True] * 5 + [False]) * 7),
        kv("gemma4.attention.key_length_swa", "u32", 256), kv("gemma4.attention.value_length_swa", "u32", 256),
    ]


def fixed3_bytes(kb, fixed_mb, tokens):
    return fixed_mb * 2 ** 20 + kb * 1024 * tokens


class KVCalcTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def gguf(self, name, entries):
        p = os.path.join(self.dir.name, name + ".gguf")
        write_gguf(p, entries)
        return p

    def test_plain_transformer_matches_known_value(self):
        # Llama-3-8B в f16: 32 слоя x 8 голов x (128+128) x 2 байта = 128 КБ на токен
        r = kvcalc.compute(kvcalc.read_meta(self.gguf("llama", llama3_8b())), "f16", "f16")
        self.assertAlmostEqual(r["kb_per_token"], 128.0, places=6)
        self.assertEqual(r["fixed_mb"], 0)
        self.assertEqual(r["attn_layers"], 32)
        # q8_0 вдвое меньше (с поправкой на блок 34/32)
        r8 = kvcalc.compute(kvcalc.read_meta(self.gguf("llama", llama3_8b())), "q8_0", "q8_0")
        self.assertAlmostEqual(r8["kb_per_token"], 128.0 * 34 / 32 / 2, places=6)

    def test_hybrid_qwen35(self):
        meta = kvcalc.read_meta(self.gguf("swift", swift_27b()))
        r = kvcalc.compute(meta, "q8_0", "q8_0")
        self.assertEqual(r["attn_layers"], 16)          # каждый 4-й из 64 основных слоёв
        self.assertEqual(r["recurrent_layers"], 48)
        self.assertAlmostEqual(r["kb_per_token"], 34.0, places=6)   # 16 x 4 x 512 x 1.0625 / 1024
        self.assertAlmostEqual(r["recurrent_mb"], 48 * (3 * 10240 * 4 + 128 * 6144 * 4) / 2 ** 20, places=6)
        self.assertAlmostEqual(r["fixed_mb"], 149.6, places=1)
        self.assertAlmostEqual(r["mtp_kb_per_token"], 2.125, places=6)  # один слой MTP-головы
        self.assertAlmostEqual(kvcalc.compute(meta, "f16", "f16")["kb_per_token"], 64.0, places=6)

    def test_swa_gemma4(self):
        meta = kvcalc.read_meta(self.gguf("gemma", gemma4_12b()))
        r = kvcalc.compute(meta, "q8_0", "q8_0")
        self.assertEqual((r["attn_layers"], r["swa_layers"]), (8, 40))
        self.assertAlmostEqual(r["kb_per_token"], 8.5, places=6)    # 8 слоёв x 1 голова x 1024 x 1.0625
        self.assertEqual(r["swa_cells"], 1536)                      # 1024 + 512, по 256
        self.assertAlmostEqual(r["swa_mb"], 255.0, places=6)        # 40 x 8 x 512 x 1.0625 x 1536
        self.assertAlmostEqual(kvcalc.expected_kv_mib(r, 4096), 8.5 * 4096 / 1024 + 255.0, places=6)

    def test_shared_kv_layers(self):
        e = llama3_8b()[:2] + [
            kv("llama.attention.head_count", "u32", 8), kv("llama.attention.head_count_kv", "u32", 2),
            kv("llama.embedding_length", "u32", 512), kv("llama.attention.key_length", "u32", 64),
            kv("llama.attention.shared_kv_layers", "u32", 8),
        ]
        e[1] = kv("llama.block_count", "u32", 24)
        r = kvcalc.compute(kvcalc.read_meta(self.gguf("sh", e)), "f16", "f16")
        self.assertEqual(r["attn_layers"], 16)  # последние 8 слоёв используют чужой KV

    def test_errors(self):
        bad = os.path.join(self.dir.name, "bad.gguf")
        with open(bad, "wb") as f:
            f.write(b"NOTGGUF-----------")
        with self.assertRaises(ValueError):
            kvcalc.read_meta(bad)
        with self.assertRaises(ValueError):
            kvcalc.compute({"general.architecture": "llama"})

    def test_fit_from_real_saves(self):
        # реальные данные: два сохранения слота Estragon-9B (n_saved:n_written)
        kb, fixed = kvcalc.fit_points([(496, 272106404), (17343, 723925460)])
        self.assertAlmostEqual(kb, 26.19, places=2)
        self.assertAlmostEqual(fixed, 246.8, places=1)
        # третья точка на той же прямой ничего не меняет
        kb3, fixed3 = kvcalc.fit_points([(496, 272106404), (17343, 723925460), (5000, int(fixed3_bytes(kb, fixed, 5000)))])
        self.assertAlmostEqual(kb3, kb, places=1)
        with self.assertRaises(ValueError):
            kvcalc.fit_points([(100, 1)])
        with self.assertRaises(ValueError):
            kvcalc.fit_points([(100, 1), (100, 2)])
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = kvcalc.main(["--fit", "496:272106404", "17343:723925460", "--name", "Estragon-9B-Q5_K_M"])
        out = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn('"Estragon-9B-Q5_K_M": 26.2', out)
        self.assertIn('"Estragon-9B-Q5_K_M": 247', out)

    def test_parse_ini_and_main(self):
        a = self.gguf("a", swift_27b())
        b = self.gguf("b", gemma4_12b())
        ini = os.path.join(self.dir.name, "models.ini")
        with open(ini, "w", encoding="utf-8") as f:
            f.write(
                "[*]\ncache-type-k = q8_0 # по умолчанию\ncache-type-v = q8_0\nparallel = 1\n\n"
                "[Swift]\nmodel = %s\nctx-size = 90000\n\n"
                "[Gemma]\nmodel = %s\ncache-type-k = f16\ncache-type-v = f16\n\n"
                "[Missing]\nmodel = /nonexistent/x.gguf\n" % (a, b))
        parsed = kvcalc.parse_ini(ini)
        self.assertEqual(parsed["Swift"]["cache-type-k"], "q8_0")
        self.assertEqual(parsed["Gemma"]["cache-type-k"], "f16")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = kvcalc.main(["--models-ini", ini])
        out = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn('"Swift": 34.0', out)
        self.assertIn('"Gemma": 16.0', out)          # f16: 8 слоёв x 1024 x 2 = 16 КБ
        self.assertIn('"Swift": 150', out)           # постоянная часть
        self.assertIn("ПРОПУЩЕНА", out)              # отсутствующий файл не роняет остальные


if __name__ == "__main__":
    unittest.main()
