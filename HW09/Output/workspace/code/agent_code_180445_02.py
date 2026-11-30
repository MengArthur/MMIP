import os
files = sorted([os.path.join('Data/stitch', f) for f in os.listdir('Data/stitch') if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
print("Files:", files)
