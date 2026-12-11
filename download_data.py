import os
import requests

def download_dataset():
    url = "https://raw.githubusercontent.com/MLdoesML/MBTI/master/mbti_1.csv"
    data_dir = "data"
    dest_path = os.path.join(data_dir, "mbti_1.csv")

    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"Created directory: {data_dir}")

    if os.path.exists(dest_path):
        print(f"Dataset already exists at: {dest_path}")
        return

    print(f"Downloading MBTI dataset from {url}...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        # Get total file size if available
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        chunk_size = 1024 * 1024  # 1MB chunks
        
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"Downloaded {downloaded / (1024*1024):.2f}MB / {total_size / (1024*1024):.2f}MB ({percent:.1f}%)")
                    else:
                        print(f"Downloaded {downloaded / (1024*1024):.2f}MB")
                        
        print("Download completed successfully!")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        if os.path.exists(dest_path):
            os.remove(dest_path)

if __name__ == "__main__":
    download_dataset()
