"""Wrapper to run UltraSinger with proper DLL directories on Windows."""
import os
import sys

# Add DLL directories before importing torchcodec
if os.name == 'nt':
    import sysconfig
    # Get the site-packages directory
    site_packages = sysconfig.get_paths()['purelib']
    torchcodec_dir = os.path.join(site_packages, 'torchcodec')
    if os.path.isdir(torchcodec_dir):
        os.add_dll_directory(torchcodec_dir)
    
    # Add FFmpeg 7.1 shared bin directory
    # (Singer root = two levels up from tools/UltraSinger)
    ffmpeg_bin = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..',
                                              'ffmpeg-7.1-shared', 'ffmpeg-7.1-full_build-shared', 'bin'))
    if os.path.isdir(ffmpeg_bin):
        os.add_dll_directory(ffmpeg_bin)

# Add UltraSinger source to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Now import and run UltraSinger
from UltraSinger import main
import sys
main(sys.argv[1:])