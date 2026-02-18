import os
import sys
import inspect
import cv2

# example: python .\pipeline\utils.py images_to_video .\data\preprocessed\frames\ .\data\videos\testvideo
def images_to_video(image_folder, output_path, fps=30, compression=1.0):
    fps = int(fps)
    compression = float(compression)
    
    if not output_path.lower().endswith(".mp4"):
        output_path += ".mp4"

    images = [img for img in os.listdir(image_folder)
              if img.lower().endswith((".jpg", ".png"))]
    images.sort()

    if not images:
        print("No images found")
        return

    first_image_path = os.path.join(image_folder, images[0])
    frame = cv2.imread(first_image_path)

    if frame is None:
        print("Error reading first image")
        return

    # get output directory
    dir_name = os.path.dirname(output_path)
    # Non-empty string means thaty directory is specified, create it if it doesn't exist
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    # If dir_name is empty, output_path is just a filename -> current directory

    original_height, original_width = frame.shape[:2]

    # Apply compression
    width = int(original_width * compression)
    height = int(original_height * compression)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for image in images:
        image_path = os.path.join(image_folder, image)
        frame = cv2.imread(image_path)

        if frame is None:
            continue

        # Resize
        if compression != 1.0:
            frame = cv2.resize(frame, (width, height),
                               interpolation=cv2.INTER_AREA)

        video.write(frame)

    video.release()
    print(f"Video saved as {output_path}")



def print_function_usage(func):
    sig = inspect.signature(func)
    params = " ".join(sig.parameters.keys())
    print(f"Usage: python file.py {func.__name__} {params}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python file.py function_name arg1 arg2 ...")
        # print all functions and args
        for name, obj in list(globals().items()):
            if inspect.isfunction(obj):
                print_function_usage(obj)
        sys.exit(1)

    function_name = sys.argv[1]
    args = sys.argv[2:]

    if function_name in globals():
        func = globals()[function_name]
        sig = inspect.signature(func)

        try:
            # Check if arguments match the function signature
            sig.bind(*args)
        except TypeError:
            print(f"Incorrect arguments for '{function_name}'")
            print_function_usage(func)
            sys.exit(1)

        func(*args)

    else:
        print(f"Function '{function_name}' not found.")
