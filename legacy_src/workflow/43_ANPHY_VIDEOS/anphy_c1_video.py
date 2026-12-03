"""Create VideoXX.mp4 from the saved 63-channel ANPHY C1 maps.

Usage: python anphy_c1_video.py 11
Only numpy, scipy, matplotlib and an FFmpeg executable are needed.
Ctrl+C or STOP_VIDEO.txt cancels safely; restart renders the night again.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

import argparse
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.spatial import Delaunay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Circle

HERE = Path(os.path.abspath(__file__)).parent
HNO = HERE.parent
STAGE_NAMES = {'W': 'Wake', 'N1': 'N1', 'N2': 'N2', 'N3': 'N3', 'R': 'REM'}


def dataset_number(value):
    text = str(value).upper().replace('EPCTL', '')
    try:
        number = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError('Datensatznummer erwartet, z.B. 11 oder EPCTL11.')
    if not 1 <= number <= 29:
        raise argparse.ArgumentTypeError('Datensatznummer muss zwischen 01 und 29 liegen.')
    return number


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', nargs='?', type=dataset_number)
    parser.add_argument('--fps', type=float, default=10,
        help='Epochen pro Video-Sekunde; Standard 10 (300-fach beschleunigt).')
    parser.add_argument('--limit', type=float, default=8,
        help='Feste symmetrische Farbskala +/- C1; Standard 8 wie Figure 2.')
    parser.add_argument('--size', type=int, default=1024,
        help='Quadratische Videogroesse in Pixeln; gerade Zahl, Standard 1024.')
    parser.add_argument('--ffmpeg', help='Optionaler Pfad zu ffmpeg.exe.')
    parser.add_argument('--overwrite', action='store_true',
        help='Vorhandenes fertiges Video erst nach erfolgreichem Export ersetzen.')
    parser.add_argument('--start-epoch', type=int, default=0,
        help='Optional: erste Epoche eines Ausschnitts (Index beginnt bei 0).')
    parser.add_argument('--max-epochs', type=int,
        help='Optional: Anzahl Epochen fuer einen kurzen Testclip.')
    args = parser.parse_args()
    if args.dataset is None:
        args.dataset = dataset_number(input('Datensatznummer (z.B. 11): ').strip())
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error('--fps muss endlich und positiv sein.')
    if not math.isfinite(args.limit) or args.limit <= 0:
        parser.error('--limit muss endlich und positiv sein.')
    if args.size < 512 or args.size % 2:
        parser.error('--size muss gerade und mindestens 512 sein.')
    if args.start_epoch < 0 or (args.max_epochs is not None and args.max_epochs <= 0):
        parser.error('Ungueltiger Epochen-Ausschnitt.')
    return args


def find_ffmpeg(explicit):
    candidates = [explicit] if explicit else [shutil.which('ffmpeg'),
        r'C:\PORTABLE\FFMpeg\bin\ffmpeg.exe']
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise RuntimeError('FFmpeg nicht gefunden. Bitte --ffmpeg PFAD angeben.')


def load_night(number):
    subject = 'EPCTL{:02d}'.format(number)
    source = HNO / '40_ANPHY_VORARBEITEN' / '07_C1_BATCH' / 'Ergebnisse' / subject / 'C1_frozen.npz'
    if not source.is_file():
        raise RuntimeError('Keine berechneten C1-Daten fuer {}: {}'.format(subject, source))
    reference = HNO / '40_ANPHY_VORARBEITEN' / '09_BESTAETIGUNG_STARTBEREIT' / 'Referenz.npz'
    with np.load(reference, allow_pickle=False) as data:
        channels = data['channels'].astype(str).tolist()
        xyz = data['xyz'].astype(float).copy()
    with np.load(source, allow_pickle=False) as data:
        original_channels = data['channels'].astype(str).tolist()
        if len(set(original_channels)) != len(original_channels):
            raise RuntimeError('Doppelte Kanalnamen in C1-Datei.')
        order = [original_channels.index(channel) for channel in channels]
        values = data['C1'][:, order].astype(float).copy()
        starts = data['epoch_start_seconds'].astype(float).copy()
        stages = data['stages'].astype(str).copy()
    if len(channels) != 63 or values.shape != (len(starts), 63) or len(stages) != len(starts):
        raise RuntimeError('Unerwartete Datenform; 63 Kanalwerte pro Epoche erforderlich.')
    if xyz.shape != (63, 3) or not np.isfinite(xyz).all():
        raise RuntimeError('Ungueltige Elektrodenkoordinaten.')
    if not np.isfinite(starts).all() or not np.allclose(np.diff(starts), 30):
        raise RuntimeError('Zeitachse muss lueckenlos aus 30-Sekunden-Epochen bestehen.')
    # Identical orientation/projection to Figure 4: source x anterior, y left.
    center = np.linalg.lstsq(np.column_stack([2 * xyz, np.ones(63)]),
        (xyz ** 2).sum(axis=1), rcond=None)[0][:3]
    relative = xyz - center
    theta = np.arccos(np.clip(relative[:, 2] / np.linalg.norm(relative, axis=1), -1, 1))
    positions = np.column_stack([-relative[:, 1], relative[:, 0]])
    positions *= (theta / np.maximum(np.linalg.norm(relative[:, :2], axis=1), 1e-9))[:, None]
    positions /= np.max(np.linalg.norm(positions, axis=1))
    if not (positions[channels.index('Fp1'), 1] > positions[channels.index('O1'), 1]
            and positions[channels.index('T7'), 0] < positions[channels.index('T8'), 0]):
        raise RuntimeError('Kopforientierung konnte nicht bestaetigt werden.')
    return values, starts, stages, positions


def interpolation_grid(positions, resolution=250):
    """Linear interpolation within electrode hull only, with fixed geometry.

    A triangle touching a missing electrode remains missing. No temporal
    interpolation, extrapolation, re-fitting, or filling of missing C1 values.
    """
    axis = np.linspace(-1.05, 1.05, resolution)
    gx, gy = np.meshgrid(axis, axis)
    points = np.column_stack([gx.ravel(), gy.ravel()])
    triangulation = Delaunay(positions)
    simplex = triangulation.find_simplex(points)
    inside = (simplex >= 0) & (np.linalg.norm(points, axis=1) <= 1.02)
    selected = simplex[inside]
    transform = triangulation.transform[selected]
    first = np.einsum('ijk,ik->ij', transform[:, :2], points[inside] - transform[:, 2])
    weights = np.column_stack([first, 1 - first.sum(axis=1)])
    return inside, triangulation.simplices[selected], weights, (resolution, resolution)


def clock_string(seconds):
    seconds = int(round(seconds))
    return '{:02d}:{:02d}:{:02d}'.format(seconds // 3600, seconds // 60 % 60, seconds % 60)


def main():
    args = arguments()
    ffmpeg = find_ffmpeg(args.ffmpeg)
    values, starts, stages, positions = load_night(args.dataset)
    if args.start_epoch >= len(values):
        raise RuntimeError('Start-Epoche liegt hinter dem Ende der Aufnahme.')
    end = len(values) if args.max_epochs is None else min(len(values), args.start_epoch + args.max_epochs)
    indices = range(args.start_epoch, end)
    total = len(indices)
    output = HERE / 'Video{:02d}.mp4'.format(args.dataset)
    partial = HERE / 'Video{:02d}.partial.mp4'.format(args.dataset)
    lock = HERE / 'Video{:02d}.lock'.format(args.dataset)
    stop = HERE / 'STOP_VIDEO.txt'
    log = HERE / 'Video{:02d}.ffmpeg.log'.format(args.dataset)
    if output.exists() and not args.overwrite:
        raise RuntimeError('{} existiert bereits; zum Ersetzen --overwrite verwenden.'.format(output.name))
    try:
        lock_stream = lock.open('x', encoding='utf-8')
    except FileExistsError:
        raise RuntimeError('Sperrdatei {} vorhanden. Falls kein Export mehr laeuft, diese loeschen.'.format(lock.name))
    process = None
    fig = None
    try:
        lock_stream.write(str(os.getpid()))
        lock_stream.close()
        # Only discard our exact temporary output; never touch a finished video.
        if partial.exists():
            partial.unlink()
        if stop.exists():
            stop.unlink()
        inside, vertices, weights, shape = interpolation_grid(positions)
        norm = Normalize(-args.limit, args.limit, clip=True)
        cmap = plt.get_cmap('coolwarm').copy()
        cmap.set_bad('#d0d0d0')
        plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 14})
        fig = plt.figure(figsize=(args.size / 100, args.size / 100), dpi=100, facecolor='white')
        ax = fig.add_axes([.10, .20, .80, .70])
        ax.set_aspect('equal')
        ax.set_xlim(-1.17, 1.17)
        ax.set_ylim(-1.13, 1.22)
        ax.axis('off')
        artist = ax.imshow(np.full(shape, np.nan), origin='lower', extent=(-1.05, 1.05, -1.05, 1.05),
            cmap=cmap, norm=norm, interpolation='nearest')
        clip = Circle((0, 0), 1.02, transform=ax.transData)
        artist.set_clip_path(clip)
        ax.add_patch(Circle((0, 0), 1.02, fill=False, linewidth=2, edgecolor='#222222'))
        ax.plot([-.13, 0, .13], [1.01, 1.18, 1.01], color='#222222', linewidth=2)
        for sign in (-1, 1):
            ax.plot(np.array([1.0, 1.10, 1.12, 1.08, 1.0]) * sign,
                [.23, .18, -.10, -.25, -.23], color='#222222', linewidth=2)
        ax.text(-1.13, .50, 'L', ha='center', fontsize=14)
        ax.text(1.13, .50, 'R', ha='center', fontsize=14)
        ax.scatter(positions[:, 0], positions[:, 1], s=17, c='#222222', zorder=4)
        missing_dots = ax.scatter([], [], marker='x', s=65, c='black', linewidths=2, zorder=5)
        header = [fig.text(x, .955, '', ha='center', va='center', fontsize=17, fontweight='bold')
            for x in (.18, .50, .82)]
        status = fig.text(.5, .175, '', ha='center', fontsize=12)
        color_ax = fig.add_axes([.18, .12, .64, .022])
        colorbar = fig.colorbar(artist, cax=color_ax, orientation='horizontal', extend='both')
        colorbar.set_label('C1  |  lower values: deeper NREM sleep signature', fontsize=12)
        fig.text(.5, .044, '30 s epochs; no temporal smoothing | Spatial interpolation between electrodes',
            ha='center', fontsize=10)
        fig.text(.5, .020, 'Gray: unavailable spatial values / outside electrode hull; black crosses: missing electrodes',
            ha='center', fontsize=10)
        command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
            '-pixel_format', 'rgb24', '-video_size', '{}x{}'.format(args.size, args.size),
            '-framerate', str(args.fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
            '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(partial)]
        print('Datensatz {:02d}: {} Epochen, {:.1f} s Video, {:.0f}-fache Zeitbeschleunigung.'.format(
            args.dataset, total, total / args.fps, 30 * args.fps), flush=True)
        print('Ziel: {}\nAbbruch: Strg+C oder STOP_VIDEO.txt in diesem Ordner.'.format(output), flush=True)
        started = time.monotonic()
        last_report = -1
        with log.open('wb') as error_stream:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=error_stream, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            for rendered, epoch in enumerate(indices, 1):
                if stop.exists():
                    raise KeyboardInterrupt
                row = values[epoch]
                field = np.full(shape[0] * shape[1], np.nan)
                field[inside] = (row[vertices] * weights).sum(axis=1)
                artist.set_data(field.reshape(shape))
                missing = ~np.isfinite(row)
                missing_dots.set_offsets(positions[missing])
                header[0].set_text('Dataset {:02d}'.format(args.dataset))
                header[1].set_text('Time ' + clock_string(starts[epoch]))
                header[2].set_text('Stage ' + STAGE_NAMES.get(stages[epoch], 'Unscored'))
                valid_count = int((~missing).sum())
                global_text = 'Global C1: {:+.2f}'.format(np.nanmean(row)) if valid_count >= 32 else 'Global C1: unavailable'
                status.set_text('{} | Valid electrodes: {}/63'.format(global_text, valid_count))
                fig.canvas.draw()
                rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
                process.stdin.write(rgb.tobytes())
                report = int(100 * rendered / total) // 5
                if report != last_report:
                    print('Datensatz {:02d}: {:5.1f}% ({}/{}) | Aufnahmezeit {} | Laufzeit {:.0f} s'.format(
                        args.dataset, 100 * rendered / total, rendered, total,
                        clock_string(starts[epoch]), time.monotonic() - started), flush=True)
                    last_report = report
            process.stdin.close()
            return_code = process.wait()
            if return_code:
                raise RuntimeError('FFmpeg fehlgeschlagen (Code {}). Details: {}'.format(return_code, log))
        if stop.exists():
            raise KeyboardInterrupt
        os.replace(str(partial), str(output))
        print('Fertig: {} ({:.1f} MB)'.format(output, output.stat().st_size / 1024 ** 2), flush=True)
        return 0
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process is not None and process.stdin is not None and not process.stdin.closed:
            try:
                process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
        if fig is not None:
            plt.close(fig)
        lock_stream.close()
        for temporary in (partial, lock):
            if temporary.exists():
                temporary.unlink()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nKontrolliert abgebrochen. Unvollstaendiges Video verworfen; fertiges Video bleibt erhalten.')
        sys.exit(130)
    except Exception as error:
        print('\nFEHLER: {}'.format(error), file=sys.stderr)
        sys.exit(1)
