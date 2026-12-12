#!/usr/bin/env python3
"""kvcalc: оценка веса кэша контекста (KV-кэша) llama.cpp по метаданным GGUF.

Читает только заголовок GGUF (модель не загружается, llama-server останавливать не нужно)
и для каждой модели считает:
  * КБ на один токен контекста (слои полного внимания: головы KV x (длина ключа + длина значения)
    x байт на элемент выбранного типа кэша);
  * постоянную часть на один диалог в МБ: состояние рекуррентных слоёв у гибридных моделей
    (Qwen3.5 и подобные) и окно скользящего внимания (SWA) у Gemma.
Результат подставляется в config.yaml прокси: llama.kv_kb_per_token и llama.kv_fixed_mb.

Это оценка по формулам; сверяйте с реальной строкой лога llama-server
"llama_kv_cache: size = X MiB (N cells ...)" (флаг --ctx печатает ожидаемое значение).

ВАЖНО: для гибридных моделей (Qwen3.5 и подобные) формула занижает размер сохранённого слота:
на Estragon-9B она дала 17 КБ/токен и 50 МБ, а два реальных сохранения (action=save) дали
26,2 КБ/токен и 247 МБ. Поэтому для моделей, которые вы собираетесь сохранять, надёжнее
калибровать по двум реальным сохранениям (n_saved и n_written из ответа llama-server):
  python3 kvcalc.py --fit 496:272106404 17343:723925460 --name Estragon-9B-Q5_K_M

Примеры:
  python3 kvcalc.py --models-ini ~/NN/llama.cpp/models.ini
  python3 kvcalc.py model.gguf --type-k q8_0 --type-v q8_0 --ctx 4096
"""
import argparse
import mmap
import os
import struct
import sys

# байт на элемент для типов кэша llama.cpp (блочные типы: размер блока / число значений в блоке)
TYPE_BYTES = {
    "f32": 4.0, "f16": 2.0, "bf16": 2.0,
    "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32, "q4_1": 20 / 32, "q4_0": 18 / 32,
    "iq4_nl": 18 / 32,
}
# окно SWA в llama.cpp: n_swa + размер микробатча, выровненное по 256 (по умолчанию --ubatch-size 512)
SWA_PAD, UBATCH = 256, 512

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
MAX_KEPT_ARRAY = 4096  # массивы длиннее (токены, merges) пропускаем


def read_meta(path):
    """Метаданные GGUF в виде словаря. Длинные массивы словаря токенов пропускаются."""
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        if mm[:4] != b"GGUF":
            raise ValueError("это не GGUF-файл")
        pos = [4]

        def unpack(fmt):
            v = struct.unpack_from(fmt, mm, pos[0])[0]
            pos[0] += struct.calcsize(fmt)
            return v

        def string(keep=True):
            n = unpack("<Q")
            s = mm[pos[0]:pos[0] + n]
            pos[0] += n
            return s.decode("utf-8", "replace") if keep else None

        def value(t):
            if t in _SCALAR:
                return unpack(_SCALAR[t])
            if t == 8:
                return string()
            if t == 9:
                et, n = unpack("<I"), unpack("<Q")
                if et == 8:  # массив строк: пропускаем (нужны только длины)
                    for _ in range(n):
                        ln = unpack("<Q")  # сначала читаем длину (она сдвигает указатель), потом пропускаем строку
                        pos[0] += ln
                    return None
                if et in _SCALAR:
                    size = _SIZE[et] * n
                    out = None
                    if n <= MAX_KEPT_ARRAY:
                        out = list(struct.unpack_from("<%d%s" % (n, _SCALAR[et][1]), mm, pos[0]))
                    pos[0] += size
                    return out
                raise ValueError("неподдерживаемый тип элементов массива: %d" % et)
            raise ValueError("неизвестный тип значения GGUF: %d" % t)

        version = unpack("<I")
        if version < 2:
            raise ValueError("слишком старая версия GGUF: %d" % version)
        unpack("<Q")  # число тензоров
        count = unpack("<Q")
        meta = {}
        for _ in range(count):
            key = string()
            meta[key] = value(unpack("<I"))
        return meta
    finally:
        mm.close()


def _pad(n, m):
    return (n + m - 1) // m * m


def compute(meta, type_k="f16", type_v="f16"):
    """Возвращает словарь с весом кэша или поднимает ValueError, если метаданных не хватает."""
    kb, vb = TYPE_BYTES[type_k], TYPE_BYTES[type_v]
    arch = meta.get("general.architecture")
    if not arch:
        raise ValueError("нет general.architecture")

    def g(key, default=None):
        return meta.get("%s.%s" % (arch, key), default)

    n_layer = g("block_count")
    if not n_layer:
        raise ValueError("нет %s.block_count" % arch)
    nextn = g("nextn_predict_layers", 0) or 0
    n_main = n_layer - nextn  # слои MTP-головы в основной кэш не входят
    n_head = g("attention.head_count")
    n_embd = g("embedding_length")
    heads_kv = g("attention.head_count_kv", n_head)
    klen, vlen = g("attention.key_length"), g("attention.value_length")
    if klen is None:
        h = n_head[0] if isinstance(n_head, list) else n_head
        klen = n_embd // h
    if vlen is None:
        vlen = klen
    klen_swa, vlen_swa = g("attention.key_length_swa", klen), g("attention.value_length_swa", vlen)
    n_swa = g("attention.sliding_window", 0) or 0
    swa_pat = g("attention.sliding_window_pattern")
    recurrent = g("attention.recurrent_layers")
    interval = g("full_attention_interval")
    shared = g("attention.shared_kv_layers", 0) or 0
    ssm = {k: g("ssm." + k) for k in ("conv_kernel", "state_size", "group_count", "inner_size")}
    is_hybrid = all(v for v in ssm.values())

    per_token = 0.0   # байт на токен (слои полного внимания)
    swa_cell = 0.0    # байт на ячейку окна SWA (по всем SWA-слоям)
    n_attn = n_swa_layers = n_rec = 0
    for i in range(n_main):
        if shared and i >= n_main - shared:
            continue  # эти слои используют KV более ранних
        if recurrent is not None and i < len(recurrent):
            if recurrent[i]:
                n_rec += 1
                continue
        elif is_hybrid and interval and (i + 1) % interval != 0:
            n_rec += 1
            continue
        hk = heads_kv[i] if isinstance(heads_kv, list) else heads_kv
        if not hk:
            continue
        swa = bool(n_swa and swa_pat and i < len(swa_pat) and swa_pat[i])
        kl, vl = (klen_swa, vlen_swa) if swa else (klen, vlen)
        b = hk * (kl * kb + vl * vb)
        if swa:
            swa_cell += b
            n_swa_layers += 1
        else:
            per_token += b
            n_attn += 1

    rec_bytes = 0.0
    if n_rec and is_hybrid:
        conv = (ssm["conv_kernel"] - 1) * (ssm["inner_size"] + 2 * ssm["group_count"] * ssm["state_size"]) * 4
        state = ssm["state_size"] * ssm["inner_size"] * 4
        rec_bytes = n_rec * (conv + state)
    swa_cells = _pad(n_swa + UBATCH, SWA_PAD) if swa_cell else 0
    swa_bytes = swa_cell * swa_cells

    mtp_kb = 0.0
    if nextn:  # MTP-голова: слои полного внимания в отдельном контексте черновой модели
        hk = heads_kv[-1] if isinstance(heads_kv, list) else heads_kv
        mtp_kb = nextn * hk * (klen * kb + vlen * vb) / 1024

    return {
        "arch": arch, "layers": n_main, "attn_layers": n_attn, "swa_layers": n_swa_layers,
        "recurrent_layers": n_rec,
        "kb_per_token": per_token / 1024,
        "fixed_mb": (rec_bytes + swa_bytes) / 2 ** 20,
        "recurrent_mb": rec_bytes / 2 ** 20, "swa_mb": swa_bytes / 2 ** 20,
        "mtp_kb_per_token": mtp_kb, "swa_cells": swa_cells,
        "type_k": type_k, "type_v": type_v,
    }


def expected_kv_mib(res, n_ctx):
    """Ожидаемое значение «KV buffer» (без рекуррентного состояния) для n_ctx ячеек."""
    return res["kb_per_token"] * n_ctx / 1024 + res["swa_mb"]


# ---------- models.ini ----------

def parse_ini(path):
    """{имя секции: {ключ: значение}} с учётом [*] как значений по умолчанию."""
    defaults, models, cur = {}, {}, None
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    for raw in lines:
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("["):
            name = line[1:line.index("]")].strip() if "]" in line else line[1:]
            cur = defaults if name == "*" else models.setdefault(name, {})
            continue
        if "=" not in line or cur is None:
            continue
        k, v = line.split("=", 1)
        k = k.strip().lower().lstrip("-").replace("_", "-")
        v = v.strip()
        for i, ch in enumerate(v):  # хвостовой комментарий
            if ch in "#;" and (i == 0 or v[i - 1] in " \t"):
                v = v[:i].strip()
                break
        cur[k] = v
    return {name: {**defaults, **body} for name, body in models.items()}


def fit_points(points):
    """Прямая «байты = постоянная часть + токены x байт на токен» по двум и более точкам
    (n_saved, n_written) из ответов llama-server на action=save (метод наименьших квадратов)."""
    if len(points) < 2:
        raise ValueError("нужно минимум две точки: токены:байты")
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    if len(set(xs)) < 2:
        raise ValueError("точки должны отличаться числом токенов")
    n = len(points)
    mx, my = sum(xs) / n, sum(ys) / n
    slope = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x in xs)
    fixed = my - slope * mx
    return slope / 1024, fixed / 2 ** 20  # КБ на токен, МБ постоянной части


def main(argv=None):
    ap = argparse.ArgumentParser(description="Вес KV-кэша llama.cpp по метаданным GGUF")
    ap.add_argument("gguf", nargs="*", help="GGUF-файлы (если не задан --models-ini)")
    ap.add_argument("--models-ini", help="путь к models.ini: считать все его модели")
    ap.add_argument("--type-k", default="f16", help="тип кэша K для файлов из командной строки")
    ap.add_argument("--type-v", default="f16", help="тип кэша V для файлов из командной строки")
    ap.add_argument("--ctx", type=int, default=4096, help="для сверки с логом: ожидаемый размер KV для N ячеек")
    ap.add_argument("--fit", nargs="+", metavar="ТОКЕНЫ:БАЙТЫ",
                    help="калибровка по реальным сохранениям слота (n_saved:n_written), минимум две точки")
    ap.add_argument("--name", default="МОДЕЛЬ", help="имя модели (как в models.ini) для вывода с --fit")
    a = ap.parse_args(argv)

    if a.fit:
        try:
            pts = [tuple(int(v) for v in item.split(":")) for item in a.fit]
            kb, fixed = fit_points(pts)
        except ValueError as e:
            ap.error("--fit: %s" % e)
        print("# по %d реальным сохранениям: %.1f КБ на токен, постоянная часть %.0f МБ" % (len(pts), kb, fixed))
        print("# --- вставьте в секцию llama: файла config.yaml ---")
        print("  kv_kb_per_token:")
        print('    "%s": %.1f' % (a.name, kb))
        print("  kv_fixed_mb:")
        print('    "%s": %.0f' % (a.name, fixed))
        for n_tok, label in ((30000, "30 тыс."), (60000, "60 тыс."), (90000, "90 тыс."), (128000, "128 тыс.")):
            print("# %s токенов: %.2f ГиБ" % (label, (fixed + kb * n_tok / 1024) / 1024))
        return 0

    jobs = []  # (имя, путь, type_k, type_v)
    if a.models_ini:
        for name, body in parse_ini(a.models_ini).items():
            if "model" not in body:
                continue
            jobs.append((name, os.path.expanduser(body["model"]),
                         body.get("cache-type-k", "f16"), body.get("cache-type-v", "f16")))
    for p in a.gguf:
        jobs.append((os.path.splitext(os.path.basename(p))[0], p, a.type_k, a.type_v))
    if not jobs:
        ap.error("нужен --models-ini или хотя бы один GGUF-файл")

    ok, failed = [], []
    for name, path, tk, tv in jobs:
        try:
            if tk not in TYPE_BYTES or tv not in TYPE_BYTES:
                raise ValueError("неизвестный тип кэша %s/%s" % (tk, tv))
            ok.append((name, compute(read_meta(path), tk, tv)))
        except (OSError, ValueError, struct.error) as e:
            failed.append((name, str(e)))

    print("%-52s %-10s %8s %10s %9s  %s" % ("модель", "арх.", "КБ/токен", "постоян.МБ", "KV@%d" % a.ctx, "заметки"))
    for name, r in ok:
        notes = []
        if r["recurrent_layers"]:
            notes.append("гибрид: %d рекуррентных слоёв (%.0f МБ состояния на диалог)" % (r["recurrent_layers"], r["recurrent_mb"]))
        if r["swa_layers"]:
            notes.append("SWA: %d слоёв, окно %d ячеек (%.0f МБ)" % (r["swa_layers"], r["swa_cells"], r["swa_mb"]))
        if r["mtp_kb_per_token"]:
            notes.append("+%.1f КБ/токен у MTP-головы" % r["mtp_kb_per_token"])
        notes.append("кэш %s/%s" % (r["type_k"], r["type_v"]))
        print("%-52s %-10s %8.1f %10.0f %8.0fM  %s" % (name[:52], r["arch"], r["kb_per_token"], r["fixed_mb"],
                                                        expected_kv_mib(r, a.ctx), "; ".join(notes)))
    for name, err in failed:
        print("%-52s ПРОПУЩЕНА: %s" % (name[:52], err))

    if ok:
        print("\n# --- вставьте в секцию llama: файла config.yaml ---")
        print("  kv_kb_per_token:")
        for name, r in ok:
            print('    "%s": %.1f' % (name, r["kb_per_token"]))
        fixed = [(n, r) for n, r in ok if r["fixed_mb"] >= 1]
        if fixed:
            print("  kv_fixed_mb:")
            for name, r in fixed:
                print('    "%s": %.0f' % (name, r["fixed_mb"]))
        print("# Сверка: после загрузки модели с -c %d в логе llama-server строка "
              "'llama_kv_cache: size = X MiB (%d cells ...)' должна дать X близкое к колонке KV@%d." % (a.ctx, a.ctx, a.ctx))
    return 1 if failed and not ok else 0


if __name__ == "__main__":
    sys.exit(main())
