import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import folium
from streamlit_folium import st_folium
from scipy.signal import butter, sosfiltfilt, find_peaks, periodogram

URL = "streamlit run https://raw.githubusercontent.com/jummijammi/Soveltavan-matematiikan-ja-fysiikan-projekti/main/app.py"
a = pd.read_csv("https://raw.githubusercontent.com/jummijammi/Soveltavan-matematiikan-ja-fysiikan-projekti/main/data/Linear%20Acceleration.csv")
gps = pd.read_csv("https://raw.githubusercontent.com/jummijammi/Soveltavan-matematiikan-ja-fysiikan-projekti/main/data/Location.csv")

# Poistetaan mittauksen enimmäiset 30s ja käytetään yhteistä aikaväliä.
gps = gps[gps['Time (s)'] >= 30]
alku = gps['Time (s)'].iloc[0]
loppu = gps['Time (s)'].iloc[-1]
t = a['Time (s)'].to_numpy()
y = a['Linear Acceleration y (m/s^2)'].to_numpy()
dt = np.median(np.diff(t))
fs = 1 / dt
# Tasavälinen näytteistys Fourier-analyysia varten.
aika = np.arange(alku, loppu, dt)
y = np.interp(aika, t, y)

# Kaistanpäästösuodatus ja huippujen laskenta.
sos = butter(3, [0.7, 3.5], btype='bandpass', fs=fs, output='sos')
suodatettu = sosfiltfilt(sos, y)
huiput, _ = find_peaks(suodatettu, distance=int(0.3 * fs),
                       prominence=0.35 * np.std(suodatettu))
askeleet = len(huiput)

# Fourier-analyysi kolmelle eri vauhdin osuudelle.
rajat = [alku, 190, 300, loppu]
fft_askeleet = 0
for i in range(3):
    osa = y[(aika >= rajat[i]) & (aika < rajat[i+1])]
    f, p = periodogram(osa, fs=fs)
    maski = (f >= 0.7) & (f <= 3.5)
    taajuus = f[maski][np.argmax(p[maski])]
    fft_askeleet += taajuus * len(osa) / fs

# Koko mittauksen tehospektritiheys.
f, psd = periodogram(y, fs=fs)

# GPS-matka Haversinen kaavalla.
lat = np.radians(gps['Latitude (°)'].to_numpy())
lon = np.radians(gps['Longitude (°)'].to_numpy())
h = np.sin(np.diff(lat)/2)**2 + np.cos(lat[:-1])*np.cos(lat[1:])*np.sin(np.diff(lon)/2)**2
matka = np.sum(2 * 6371000 * np.arcsin(np.sqrt(h)))
nopeus = matka / (loppu - alku) * 3.6
askelpituus = matka / askeleet

st.set_page_config(page_title='Liikunnan analyysi', layout='wide')
st.title('Kävelyn ja juoksun analyysi')
st.write('Phyphox-mittaus. Ensimmäiset 30 sekuntia rajattu pois.')
c1, c2, c3 = st.columns(3)
c1.metric('Askeleet (suodatus)', askeleet)
c2.metric('Askeleet (Fourier)', round(fft_askeleet))
c3.metric('Keskinopeus', f'{nopeus:.2f} km/h')
c4, c5 = st.columns(2)
c4.metric('Matka', f'{matka:.2f} m')
c5.metric('Askelpituus', f'{askelpituus:.2f} m')

st.subheader('Suodatettu kiihtyvyys')
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(aika, suodatettu)
ax.plot(aika[huiput], suodatettu[huiput], 'r.', markersize=2)
ax.set(xlabel='Aika (s)', ylabel='Kiihtyvyys (m/s²)')
ax.grid()
st.pyplot(fig)
plt.close(fig)

st.subheader('Tehospektritiheys')
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(f, psd)
ax.set(xlabel='Taajuus (Hz)', ylabel='Teho)', xlim=(0, 5))
ax.grid()
st.pyplot(fig)
plt.close(fig)

st.subheader('Reitti kartalla')
pisteet = gps[['Latitude (°)', 'Longitude (°)']].to_numpy().tolist()
kartta = folium.Map(location=pisteet[0], zoom_start=16)
folium.PolyLine(pisteet, color='blue').add_to(kartta)
kartta.fit_bounds(pisteet)
st_folium(kartta, width=900, height=450)

