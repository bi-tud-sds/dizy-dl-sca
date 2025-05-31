import gdown
import zipfile
import os

def download(url, download_path, extract_path, logger):
    # Ensure directories exist
    download_dir = os.path.dirname(download_path)
    if download_dir:
        os.makedirs(download_dir, exist_ok=True)
    os.makedirs(extract_path, exist_ok=True)

    # Download the dataset file
    try:
        logger.info("Downloading dataset ZIP file...")
        gdown.download(url, download_path, quiet=False)
    except Exception as e:
        logger.error(f"Error downloading dataset ZIP file: {e}")
        return

    # Unzip dataset
    try:
        logger.info("Extracting dataset from downloaded ZIP file...")
        with zipfile.ZipFile(download_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        logger.info("Extraction completed.")
    except Exception as e:
        logger.info(f"Error extracting dataset files: {e}")