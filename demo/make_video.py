"""Narrated demo video (2026-11-30): slides of presentation/main.pdf + the replay animations, with a Windows
text-to-speech voice-over. Output demo/demo_video.mp4 (1920x1080, 30 fps).
    py make_video.py            (needs presentation/main.pdf and demo/replay_*.mp4)
Narration text is in SEG below; each segment lasts as long as its narration (+0.8 s), video clips are frozen on
their last frame if the narration is longer."""
import subprocess
import sys
import wave
from pathlib import Path

import imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()
D = Path(__file__).resolve().parent
R = D.parent
W = D / 'video_build'
W.mkdir(exist_ok=True)
PDF = R / 'presentation' / 'main.pdf'

# (slide number in main.pdf | replay mp4 name, narration)
SEG = [
    (1, 'Task aware compression of flight telemetry for quickest fault detection. This video walks through the problem, '
        'the method and loss function, the results, and replays of real test flights.'),
    (2, 'The result in one slide. We compress two hundred ninety seven sensor channels to only eight numbers per time step. '
        'With this code, the detector catches seventy eight percent of faults, more than the seventy one percent we get '
        'from the full uncompressed data, with a median delay of forty one seconds, at a five percent false alarm budget.'),
    (5, 'Why compress? An aircraft logs hundreds of channels several times per second. Storing or sending all of it is '
        'expensive. But a code trained only to reconstruct the data can throw away the small deviations that reveal a fault. '
        'Task aware compression trains the compressor for both goals at once, with a weight lambda for the trade off.'),
    (6, 'The problem is quickest change detection. Up to an unknown change point the flight is normal, after it a fault is active. '
        'We only see the compressed stream. We want to raise the alarm as soon as possible after the change, while keeping '
        'false alarms in normal flights below five percent.'),
    (8, 'The data are simulated Boeing seven four seven cruise flights in J S B Sim, with turbulence, wind and sensor noise. '
        'Each flight window is three hundred seconds at four hertz. There are fourteen fault types: sensor faults, control '
        'surface faults, and throttle faults, with equal counts in every split.'),
    (11, 'The pipeline. A transformer encoder turns each step into a code of eight or sixty four numbers. A decoder '
         'reconstructs the data. Two causal density models, q zero for normal and q one for faulty, score each code. '
         'The score is the log likelihood ratio, and a CUSUM accumulates it and raises the alarm when it crosses the threshold h.'),
    (12, 'Why this works. In normal flight the expected score must be negative, so the CUSUM stays near zero. After a fault it '
         'must be positive, so the CUSUM climbs. The larger the separation, the faster the detection. Checking that the normal '
         'score is negative is Algorithm one.'),
    (14, 'The training loss has three parts. One minus lambda times the reconstruction error. Lambda times two task terms: '
         'minus log of the separation J one on faulty flights, and minus log of J zero on normal flights. And a small entropy '
         'term that keeps the code predictable. J one positive means faulty flights score above zero. J zero positive means '
         'normal flights score below zero.'),
    (16, 'Training runs in four stages: an autoencoder, fitting q zero and q one, joint training where the encoder sees the '
         'full task aware loss, and a final refit. After training, the threshold is calibrated on validation normal flights '
         'for a five percent false alarm rate, and tested on held out flights.'),
    (18, 'First problem. With only the abnormal term in the loss, normal flights scored positive on average in eleven of twelve '
         'earlier models, so Algorithm one failed and detection stayed low.'),
    (19, 'Fix one. We freeze the encoder and decoder and fine tune only q zero and q one for ten epochs, with a hinge that pushes '
         'each normal flight below minus one half and each faulty flight above plus one half. The reconstruction is unchanged.'),
    (20, 'Second problem. Normal and faulty batches were encoded separately, so batch normalization leaked the class label during '
         'training. Fix two: encode one mixed batch. After the fix, training and evaluation agree.'),
    (22, 'With the fixes, the combined loss decreases during training, and both separations end above zero.'),
    (23, 'Over lambda, the reconstruction error rises monotonically for d equals eight, as expected. Detection after the fine tune '
         'is fifty seven to seventy eight percent, above the uncompressed baseline at lambda zero point eight. Detection is not '
         'monotonic in lambda.'),
    (25, 'All versions at a glance. The supervisor loss with both task terms, the batch norm fix and the fine tune is the best, '
         'at seventy eight percent.'),
    (26, 'On held out test flights, ninety percent of normal flights score below zero and eighty nine percent of faulty flights '
         'score above zero, exactly what the theory asks for.'),
    (27, 'Per fault type, the compressed detector is equal or better than the uncompressed one on eleven of fourteen types. '
         'The hardest case is loss of control surface effectiveness, where the autopilot hides the fault.'),
    ('replay_PC1874.mp4', 'Now a replay of a real test flight: an elevator oscillation. Watch the score jump at the fault, the '
                          'CUSUM rise, and the alarm nine seconds after the fault started.'),
    ('replay_PC1691.mp4', 'A pitch sensor bias: the pitch reading suddenly drops by about two and a half degrees. The alarm comes seventeen seconds after the fault.'),
    ('replay_PN0829.mp4', 'And a normal flight. The score stays below zero, the CUSUM stays far below the threshold, and there is no alarm.'),
    (31, 'The same flights can be replayed in three D in FlightGear with the script f g replay dot p y, which shows the CUSUM, '
         'the fault and the alarm on screen.'),
    (33, 'Limits. The test false alarm rate is three to ten percent across models, estimated on only one hundred forty flights; '
         'one seed per setting; and detection is not monotonic in lambda. Next steps are more seeds and more normal flights.'),
    (34, 'Everything can be reproduced with the commands on this slide. All trained weights and scores are included, so the '
         'figures, slides and demos run without a G P U.'),
    (35, 'In summary: eight numbers per step, seventy eight percent detection, and both separation conditions hold on test flights. Thank you.'),
]

PS = r'''Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('Microsoft Zira Desktop'); $s.Rate = 0
$s.SetOutputToWaveFile($args[0]); $s.Speak([IO.File]::ReadAllText($args[1])); $s.Dispose()'''


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    (W / 'tts.ps1').write_text(PS, encoding='utf-8')
    run(['pdftoppm', '-png', '-scale-to-x', '1920', '-scale-to-y', '1080', str(PDF), str(W / 'slide')])
    slides = sorted(W.glob('slide-*.png'))
    parts = []
    for k, (src, text) in enumerate(SEG):
        txt, wav, out = W / f'n{k:02d}.txt', W / f'n{k:02d}.wav', W / f'part{k:02d}.mp4'
        txt.write_text(text, encoding='utf-8')
        run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(W / 'tts.ps1'), str(wav), str(txt)])
        with wave.open(str(wav)) as w_:
            dur = w_.getnframes() / w_.getframerate() + 0.8
        enc = ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-r', '30', '-c:a', 'aac', '-ar', '44100', '-ac', '2']
        if isinstance(src, int):
            run([FF, '-y', '-loop', '1', '-i', str(slides[src - 1]), '-i', str(wav), '-t', f'{dur:.2f}',
                 '-vf', 'scale=1920:1080,format=yuv420p', '-af', 'apad', *enc, str(out)])
        else:
            run([FF, '-y', '-i', str(D / src), '-i', str(wav), '-filter_complex',
                 '[0:v]scale=1920:1080,tpad=stop_mode=clone:stop_duration=30[v];[1:a]apad[a]',
                 '-map', '[v]', '-map', '[a]', '-t', f'{max(dur, 16.0):.2f}', *enc, str(out)])
        parts.append(out)
        print(k, src, f'{dur:.1f}s', flush=True)
    (W / 'list.txt').write_text(''.join(f"file '{p.as_posix()}'\n" for p in parts))
    run([FF, '-y', '-f', 'concat', '-safe', '0', '-i', str(W / 'list.txt'), '-c', 'copy', str(D / 'demo_video.mp4')])
    print('ok', D / 'demo_video.mp4')


if __name__ == '__main__':
    sys.exit(main())
