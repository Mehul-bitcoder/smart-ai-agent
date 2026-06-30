#!/usr/bin/env python3
"""
Generate catalog_lexicon.json from BH_PD.xlsx without rebuilding FAISS.
Outputs: backend/data_source/catalog_lexicon.json
"""
import os
import json
import pandas as pd


def main():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    excel_path = os.path.join(base_dir, "data", "BH_PD.xlsx")
    out_dir = os.path.join(base_dir, "data_source")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "catalog_lexicon.json")

    df = pd.read_excel(excel_path)

    if "main_category" not in df.columns:
        raise RuntimeError("Column 'main_category' not found in BH_PD.xlsx")

    mains = sorted({str(x).strip() for x in df["main_category"].dropna().unique()})

    sub_by_main = {}
    if "sub_category" in df.columns:
        for main in mains:
            subs = (
                df.loc[df["main_category"] == main, "sub_category"].dropna().astype(str)
            )
            sub_by_main[main] = sorted({s.strip() for s in subs.unique()})
    else:
        sub_by_main = {m: [] for m in mains}

    lex = {
        "main_categories": mains,
        "sub_categories_by_main": sub_by_main,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(lex, f, ensure_ascii=False, indent=2)

    print(f"Wrote catalog lexicon: {out_path}")


if __name__ == "__main__":
    main()
