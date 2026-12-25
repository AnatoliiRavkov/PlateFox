"""Show a camera or video in a window with plates marked. Uses tkinter, no GUI build of OpenCV needed.

python examples/live_window.py 0            # camera number, video file or env:CAMERA_URL
"""
import argparse
import os
import tkinter
from queue import Empty, Full, Queue
from threading import Thread

from PIL import Image, ImageTk

from platefox import PlateRecognizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    source = os.environ[args.source[4:]] if args.source.startswith("env:") else args.source
    source = int(source) if source.isdecimal() else source
    pictures = Queue(maxsize=1)
    window = tkinter.Tk()
    window.title("PlateFox")
    label = tkinter.Label(window)
    label.pack()
    with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2) as reader:
        def work():
            try:
                for frame in reader.iter_video(source, fps=args.fps):
                    picture = Image.fromarray(reader.annotate(frame.image, frame.plates)[:, :, ::-1])
                    picture.thumbnail((1280, 720))
                    try:
                        pictures.put(picture, timeout=1)
                    except Full:
                        continue
            except (OSError, RuntimeError) as error:
                print("video stopped:", type(error).__name__)

        def show():
            try:
                label.image = ImageTk.PhotoImage(pictures.get_nowait())
                label.configure(image=label.image)
            except Empty:
                pass
            window.after(20, show)

        worker = Thread(target=work, daemon=True)
        worker.start()
        show()
        window.mainloop()
        reader.stop.set()
        worker.join(10)


if __name__ == "__main__":
    main()
