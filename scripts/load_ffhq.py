import os
from datasets import load_dataset


def main():
    output_dir = "private_qualitative/ffhq_subset"
    os.makedirs(output_dir, exist_ok=True)

    # FFHQ über Hugging Face im Streaming-Modus laden (lädt nur benötigte Bilder)
    # Hinweis: Falls "marcosv/ffhq-dataset" nicht verfügbar ist, alternativ "merkol/ffhq-256" nutzen
    dataset = load_dataset("marcosv/ffhq-dataset", split="train", streaming=True)

    target_count = 500
    saved = 0

    for idx, item in enumerate(dataset, start=1):
        img = item["image"]
        filename = f"ffhq_{idx:05d}.png"
        img.save(os.path.join(output_dir, filename))

        saved += 1
        if saved % 50 == 0:
            print(f"{saved}/{target_count} Bilder gespeichert...")

        if saved >= target_count:
            break

    print(f"Fertig! {saved} FFHQ-Bilder wurden in '{output_dir}' gespeichert.")


if __name__ == "__main__":
    main()