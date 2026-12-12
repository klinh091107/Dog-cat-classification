def main():
    parser = argparse.ArgumentParser(description="Train MLP, VGG16 hoặc ResNet18 và lưu model.")
    parser.add_argument("--model", choices=[*MODEL_FILES, "all"], default="all")
    parser.add_argument("--data-dir", type=Path, default=Path(
        "/kaggle/input/datasets/ashfakyeafi/cat-dog-images-for-classification"))
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Chỉ dùng khi đã chốt cấu hình; đánh giá thêm trên test.")
    parser.add_argument("--overwrite", action="store_true", help="Cho phép ghi đè model đã lưu.")
    args = parser.parse_args()
    
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs và batch-size phải lớn hơn 0.")
    selected = list(MODEL_FILES) if args.model == "all" else [args.model]
    existing = [str(args.models_dir / MODEL_FILES[n]) for n in selected
                if (args.models_dir / MODEL_FILES[n]).exists()]
    
    if existing and not args.overwrite:
        parser.error("Model đã tồn tại: " + ", ".join(existing) + ". Dùng --overwrite để train lại.")
   
    if not (args.data_dir / "cat_dog.csv").is_file() or not (args.data_dir / "cat_dog").is_dir():
        parser.error("data-dir phải chứa cat_dog.csv và thư mục cat_dog/.")
   
    import pandas as pd
    from sklearn.model_selection import train_test_split
    df = pd.read_csv(args.data_dir / "cat_dog.csv")
    if not {"image", "labels"}.issubset(df.columns) or df[["image", "labels"]].isna().any().any():
        parser.error("CSV cần hai cột image, labels và không có giá trị thiếu.")
    if set(df["labels"].unique()) != {0, 1}:
        parser.error("labels phải gồm 0=mèo và 1=chó.")
    X_train, X_temp, y_train, y_temp = train_test_split(
        df["image"], df["labels"], test_size=0.3, random_state=845, stratify=df["labels"])
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=2/3, random_state=845, stratify=y_temp)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    splits = X_train, X_valid, X_test, y_train, y_valid, y_test
    for name in selected:
        print(f"\n--- Training {name} ---")
        train_one(name, splits, args)


if __name__ == "__main__":
    main()
