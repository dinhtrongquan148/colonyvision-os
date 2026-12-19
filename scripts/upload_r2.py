"""Upload exported ONNX model to Cloudflare R2 (S3-compatible object storage)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def upload_to_r2(
    model_path: Path,
    account_id: str,
    access_key_id: str,
    secret_access_key: str,
    bucket_name: str,
    object_key: str = "models/best.onnx",
    public_base_url: str = "",
) -> str:
    try:
        import boto3  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "boto3 is required for Cloudflare R2 uploads. Install with: pip install -e '.[storage]'"
        ) from exc

    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    endpoint_url = f"https://{account_id}.r2.cloudflarestorage.com"
    client = boto3.client(
        service_name="s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        region_name="auto",
    )

    client.upload_file(
        Filename=str(model_path),
        Bucket=bucket_name,
        Key=object_key,
        ExtraArgs={
            "ContentType": "application/octet-stream",
            "CacheControl": "public, max-age=31536000, immutable",
        },
    )

    base = public_base_url.rstrip("/")
    public_url = f"{base}/{object_key}" if base else f"{endpoint_url}/{bucket_name}/{object_key}"
    print(f"[ColonyVision] Uploaded to Cloudflare R2: {public_url}")
    print(f"[ColonyVision] Set VITE_MODEL_URL={public_url}")
    return public_url


def main(argv: list[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv  # type: ignore[import-untyped]

        load_dotenv()
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="Upload ONNX model to Cloudflare R2.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("runs/detect/colonyvision_yolo11n/weights/best.onnx"),
        help="Path to exported .onnx model.",
    )
    parser.add_argument("--key", default="models/best.onnx", help="Destination object key in R2 bucket.")
    args = parser.parse_args(argv)

    account_id = os.getenv("R2_ACCOUNT_ID", "").strip()
    access_key_id = os.getenv("R2_ACCESS_KEY_ID", "").strip()
    secret_access_key = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
    bucket_name = os.getenv("R2_BUCKET_NAME", "").strip()
    public_base_url = os.getenv("R2_PUBLIC_BASE_URL", "").strip()

    if not all([account_id, access_key_id, secret_access_key, bucket_name]):
        raise RuntimeError(
            "Missing R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, or R2_BUCKET_NAME in .env."
        )

    upload_to_r2(
        model_path=args.model,
        account_id=account_id,
        access_key_id=access_key_id,
        secret_access_key=secret_access_key,
        bucket_name=bucket_name,
        object_key=args.key,
        public_base_url=public_base_url,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
