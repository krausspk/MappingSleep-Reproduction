# --------------------------------------------------------------------
#                            GLOBALS
# --------------------------------------------------------------------

from numpy import set_printoptions
set_printoptions(formatter={'float': '{: g}'.format})

RAW_DATA_PATH = 'E:/RAW_EEG_NBG'

PROC_DATA_PATH = 'E:/PROC_EEG_NBG'

DataSets = [5,8,9,10,11, 12,13,14,15,16, 17,18,19,20,21, 22,23,24,32,33]
ReprDataSets = DataSets
#DataSets = [33]

Channels_RES = [
'Fp1', 'Fz', 'F3', 'F7', 'FT9', 'FC5','FC1', 'C3',
'T7', 'TP9', 'CP5', 'CP1', 'Pz', 'P3', 'P7', 'O1',
'Oz', 'O2', 'P4', 'P8', 'TP10', 'CP6', 'CP2', 'Cz',
'C4', 'T8', 'FT10', 'FC6', 'FC2', 'F4', 'F8', 'Fp2',
'AF7', 'AF3', 'AFz', 'F1', 'F5', 'FT7', 'FC3', 'C1',
'C5', 'TP7','CP3', 'P1', 'P5', 'PO7', 'PO3', 'POz',
'PO4', 'PO8', 'P6', 'P2', 'CPz', 'CP4', 'TP8', 'C6',
'C2', 'FC4', 'FT8', 'F6', 'AF8', 'AF4', 'F2', 'Iz'
]

NC = 64 # number of EEG channels
VPS = 256 # goal nr. of EEG values per second 
fs = float(VPS) # sampling frequency (Hz)
SPE = 30 # seconds per epoch
VPE = SPE * VPS # values per epoch

NF = 1000 # nr. of frequency channels
NR = 1000 # nr. of representative spectra per dataset

lowFreq = 0.1 # low cutoff frequency in Hz
higFreq = 60 # high cutoff frequency in Hz

maxAmplitude = 1e-3 # max. momentary amplitude of signals
maxRMS = 1e-5 # max. RMS power around 50 Hz

lowcut = 45.0 # lower power cutoff frequency (Hz)
highcut = 55.0 # higher power cutoff frequency (Hz)

order = 6 # order of Butterworth filter

# --------------------------------------------------------------------

def LoopInfo(T,NT):
  txt = '%d of %d' % (T,NT-1)
  print('\r',txt,end='')
  return
  
# --------------------------------------------------------------------

