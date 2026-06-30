#!/usr/bin/env python3
"""
Analyze available product categories for LLM-based search design
"""
import pandas as pd


def analyze_categories():
    """Analyze what products we actually have available"""
    df = pd.read_excel("data/BH_PD.xlsx")

    print("=== AVAILABLE PRODUCT CATEGORIES ===")
    print("Main categories with sub-categories:")

    for main_cat in df["main_category"].unique():
        print(f"\n{main_cat}:")
        sub_cats = df[df["main_category"] == main_cat]["sub_category"].unique()
        for sub in sorted(sub_cats):
            count = len(
                df[(df["main_category"] == main_cat) & (df["sub_category"] == sub)]
            )
            print(f"  - {sub}: {count} products")

    print("\n=== SAMPLE TITLES BY CATEGORY ===")
    for main_cat in ["Furniture", "lights", "Rugs"]:
        print(f"\n{main_cat} sample titles:")
        sample_titles = df[df["main_category"] == main_cat]["title"].head(5).tolist()
        for i, title in enumerate(sample_titles, 1):
            print(f"  {i}. {title}")


if __name__ == "__main__":
    analyze_categories()
