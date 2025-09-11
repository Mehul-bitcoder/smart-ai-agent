#!/usr/bin/env python3
"""
Clean ALL blogs and save to cleaned_blogs directory.
"""
import sys
from pathlib import Path

STOP_MARKERS = [
    "## get started with beautiful homes",
    "## thank you",
    "##  something went wrong",
    "## appointment scheduled",
    "discover your style",
    "##  get an instant mood board",
    "## similar articles",
    "book free site visit",
]


def clean_blog_content_standalone(content: str) -> str:
    lines = content.split("\n")
    # Find first real H1 that isn't '# No Title'
    start_idx = 0
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("# ") and s.lower() != "# no title":
            start_idx = i
            break

    def is_stop_line(text: str) -> bool:
        t = text.strip().lower()
        if any(t.startswith(m) for m in STOP_MARKERS):
            return True
        if t.startswith("leave your information"):
            return True
        return False

    cleaned = []
    i = start_idx
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        if is_stop_line(line):
            break
        if line.startswith("**Source URL:**") or line.startswith("**Scraped on:**"):
            i += 1
            continue
        if line.startswith("!["):
            i += 1
            continue
        lower = line.lower()
        if any(
            lower.startswith(p)
            for p in (
                "close",
                "1/ ",
                "2/ ",
                "3/ ",
                "4/ ",
                "5/ ",
                "6/ ",
                "previous question",
                "time slot",
                "please select date",
                "schedule appointment",
                "submit again",
                "book free site visit",
            )
        ):
            i += 1
            continue
        if "(tel:" in lower:
            i += 1
            continue
        if line.startswith("- [ ") and "](" in line:
            i += 1
            continue
        cleaned.append(raw)
        i += 1
    # normalize blank lines
    out = []
    blanks = 0
    for ln in cleaned:
        if ln.strip() == "":
            blanks += 1
            if blanks <= 1:
                out.append("")
        else:
            blanks = 0
            out.append(ln.rstrip())
    return "\n".join(out).strip()


def clean_and_save_blog(input_path: Path, output_dir: Path):
    """Clean a blog and save it to the output directory"""
    raw = input_path.read_text(encoding="utf-8")
    cleaned = clean_blog_content_standalone(raw)

    # Create output filename
    output_filename = input_path.name
    output_path = output_dir / output_filename

    # Save cleaned blog
    output_path.write_text(cleaned, encoding="utf-8")

    # Print stats
    reduction = (len(raw) - len(cleaned)) / len(raw) * 100
    print(f"✅ {input_path.name}")
    print(f"   RAW: {len(raw):,} chars → CLEAN: {len(cleaned):,} chars")
    print(f"   REDUCTION: {reduction:.1f}%")
    print(f"   SAVED: {output_path}")
    print()


def main():
    # Create output directory
    output_dir = Path("data/cleaned_blogs")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("🧹 Cleaning ALL blogs...")
    print(f"📁 Output directory: {output_dir}")
    print("=" * 60)

    # Get ALL blog files
    blogs_dir = Path("data/blogs")
    blog_files = sorted([f for f in blogs_dir.glob("*.md")])

    if not blog_files:
        print("❌ No blog files found in data/blogs")
        return

    print(f"📚 Found {len(blog_files)} blogs to clean")
    print()

    # Clean and save each blog
    total_raw = 0
    total_clean = 0

    for i, blog_file in enumerate(blog_files, 1):
        print(f"Processing {i}/{len(blog_files)}...")
        clean_and_save_blog(blog_file, output_dir)
        total_raw += len(blog_file.read_text(encoding="utf-8"))
        total_clean += len((output_dir / blog_file.name).read_text(encoding="utf-8"))

    # Summary
    print("=" * 60)
    print("📊 CLEANING SUMMARY")
    print("=" * 60)
    print(f"Total blogs processed: {len(blog_files)}")
    print(f"Total raw characters: {total_raw:,}")
    print(f"Total clean characters: {total_clean:,}")
    overall_reduction = (total_raw - total_clean) / total_raw * 100
    print(f"Overall reduction: {overall_reduction:.1f}%")
    print(f"Clean blogs saved to: {output_dir}")
    print()
    print("🎉 Ready to use clean blogs for indexing!")


if __name__ == "__main__":
    main()
