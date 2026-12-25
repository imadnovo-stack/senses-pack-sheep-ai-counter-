"""Sheep registry: code A01.. by size class, log crossings per code."""
import csv, json, os
REG = os.path.join(os.path.dirname(__file__), "sheep_registry.json")

def size_class(px_height):
    return "large" if px_height >= 220 else "medium" if px_height >= 150 else "small"

def assign(px_height):
    reg = json.load(open(REG)) if os.path.exists(REG) else []
    code = f"A{len(reg)+1:02d}"
    reg.append({"code": code, "size": size_class(px_height), "px": px_height})
    json.dump(reg, open(REG, "w"), indent=2)
    return code
