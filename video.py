"""Stream OpenCV frames into browser-compatible H.264 MP4 files."""
import subprocess

from imageio_ffmpeg import get_ffmpeg_exe


class VideoWriter:
    def __init__(self, path, fps, size):
        width, height = size
        self.proc = subprocess.Popen([
            get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-f', 'rawvideo',
            '-pix_fmt', 'bgr24', '-s', f'{width}x{height}', '-r', str(fps),
            '-i', 'pipe:0', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)
        ], stdin=subprocess.PIPE)

    def write(self, frame):
        self.proc.stdin.write(frame.tobytes())

    def release(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError('FFmpeg failed to encode H.264 video')
