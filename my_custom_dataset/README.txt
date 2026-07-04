MY CUSTOM DATASET INSTRUCTIONS

To train the models on your own custom sounds and noises:

1. Put your audio files (.wav, .ogg, or .mp3) inside the "train_audio" folder.
2. You can organize them in one of two ways:

   A) BY SUBFOLDERS (Recommended):
      Create subfolders inside "train_audio" named after your labels, and put the audio files inside. For example:
      train_audio/
      ├── noise/
      │   ├── fan_hum.wav
      │   └── rain_static.ogg
      └── bird/
          ├── chirping.wav
          └── sparrow.mp3

   B) BY FILENAME PREFIX:
      Put all audio files directly in "train_audio" and prefix the filenames with the label followed by an underscore. For example:
      - noise_rain.wav
      - bird_sparrow.ogg
      - noise_wind.mp3

3. Run the pipeline command:
   python run_pipeline.py

The code will automatically scan the folder, build your dataset mapping, and train the baseline and main models on your sounds!
