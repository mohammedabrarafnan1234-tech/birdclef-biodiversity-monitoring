#!/usr/bin/env python3
import os
import sys

def main():
    import socket
    socket.setdefaulttimeout(30.0)  # Enforce 30-second socket timeout to prevent indefinite hangs
    
    try:
        import requests
        original_request = requests.Session.request
        def timeout_request(self, method, url, **kwargs):
            # Enforce strict timeout overrides on all HTTP calls
            kwargs['timeout'] = (10.0, 15.0)  # 10s connect, 15s read timeout
            return original_request(self, method, url, **kwargs)
        requests.Session.request = timeout_request
        print("Enforced global requests timeout overrides.")

        original_iter_content = requests.Response.iter_content
        def robust_iter_content(self, chunk_size=1, decode_unicode=False):
            iterator = original_iter_content(self, chunk_size, decode_unicode)
            import time
            while True:
                start_time = time.time()
                try:
                    chunk = next(iterator)
                except StopIteration:
                    break
                elapsed = time.time() - start_time
                if elapsed > 15.0:
                    raise requests.exceptions.Timeout(f"Chunk read took too long: {elapsed:.2f}s")
                yield chunk
        requests.Response.iter_content = robust_iter_content
        print("Enforced robust chunk download timeout.")
    except ImportError:
        pass

    print("Initializing download via kagglehub...")
    try:
        # pyrefly: ignore [missing-import]
        import kagglehub
    except ImportError:
        print("Error: 'kagglehub' is not installed. Run 'pip install kagglehub' first.")
        sys.exit(1)

    print("Downloading 'birdclef-2026' competition files...")
    print("Note: If this is your first time, you may need Kaggle credentials configured")
    print("either in ~/.kaggle/kaggle.json or as KAGGLE_USERNAME and KAGGLE_KEY env vars.")
    print("You also need to accept the competition rules on kaggle.com/competitions/birdclef-2026.")
    
    import time
    max_retries = 30
    retry_delay = 10
    path = None
    
    for attempt in range(1, max_retries + 1):
        try:
            print(f"\n--- Download attempt {attempt}/{max_retries} ---")
            path = kagglehub.competition_download('birdclef-2026')
            print("\nSUCCESS! Path to competition files:", path)
            break
        except Exception as e:
            print(f"\nAttempt {attempt} failed with error: {e}")
            if attempt < max_retries:
                print(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
            else:
                print("All retry attempts exhausted.")
                
    if path:
        # Save a symlink or info file locally
        os.makedirs("data", exist_ok=True)
        with open("data/dataset_path.txt", "w") as f:
            f.write(path)
        print("Saved dataset path to data/dataset_path.txt")
    else:
        print("\nFailed to download dataset automatically.")
        print("\nTip: If you don't have Kaggle credentials yet, you can still run our end-to-end pipeline")
        print("using the synthetic/mock data generator provided in 'run_pipeline.py'.")

if __name__ == "__main__":
    main()
