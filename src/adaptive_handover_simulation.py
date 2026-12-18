# Algoritmo de Seleccion Adaptativa de Red

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats
from scipy.signal import lfilter
import os, sys, time, pickle
import concurrent.futures
from typing import Any
import warnings
warnings.filterwarnings('ignore')

RSSI_0       = -50.0
N_PATH       = 3.5
D_BS_KM      = 8.0
D0_KM        = 1.0
SIGMA_SHADOW = 8.0

AR1_SHADOW   = 0.95

RSSI_MIN     = -95.0
RSSI_RECOV   = -90.0
N_WINDOW     = 20
T_S          = 1
PER_MAX      = 0.05
T_TX         = 30
JITTER_TX_S  = 2.0

V_BAT        = 3.7
I_RX_MA      = 12.0
I_TX_SAT_MA  = 220.0

T_EXTRA_REACT_S = 2.0

LAT_NTN_REACT_MIN_S = 10.0
LAT_NTN_REACT_MAX_S = 15.0
LAT_NTN_PROAC_MIN_S =  5.0
LAT_NTN_PROAC_MAX_S =  8.0

MU_DURACION_S   = 3 * 60

HORA_INICIO_H = 0.0

RAMPA_FALLA_S = 0.0
COOLDOWN_HO     = 30
DWELL_RETORNO_S = 30

PING_PONG_WINDOW_S = 120

PROB_P0 = 0.20; PROB_P1 = 0.50; PROB_P2 = 0.30
T_HORIZON_P0 = 90; T_HORIZON_P1 = 60; T_HORIZON_P2 = 45

H_KM=500.0; R_TIERRA_KM=6371.0; INC_DEG=53.0

RAAN_SPAN_DEG = 180.0
LAT_OBS_DEG=-23.5; LON_OBS_DEG=-68.0
ELEV_MIN_DEG=10.0; ELEV_MAX_DEG=90.0
P_PERDIDA_ELEV_MIN=0.30

N_PER_PKTS = 20

PER_SOFT_MARGEN_DB = 0.0

TIEMPO_TOTAL_S  = 2 * 3600    
N_BOOTSTRAP     = 500         
N_SEEDS         = 20          
ESCENARIOS_SATS = [20]        
MAX_WORKERS_DEV = 4           
E_MON_POR_PASO = (I_RX_MA / 1000) * V_BAT * T_S * 1000  

BASE_SEED_PKTS = 999

USAR_CRN = True

def generar_paquetes_tx(seed_pkts):
    rng    = np.random.default_rng(seed_pkts)
    t_base = np.arange(0, TIEMPO_TOTAL_S, T_TX, dtype=float)
    t_base += rng.uniform(-JITTER_TX_S, JITTER_TX_S, len(t_base))
    t_pkts  = np.clip(t_base, 0, TIEMPO_TOTAL_S - 1).astype(int)
    u       = rng.uniform(size=len(t_pkts))
    p_pkts  = np.where(u < PROB_P0, 0,
              np.where(u < PROB_P0 + PROB_P1, 1, 2)).astype(np.int8)
    return t_pkts, p_pkts

def construir_mapa_pkts(t_pkts):
    mapa = {}
    for idx, t in enumerate(t_pkts):
        k = int(t)
        mapa.setdefault(k, []).append(idx)
    return mapa

def construir_prioridad_proxima(t_pkts, p_pkts, n_seconds, horizonte_max=180):
    prio_prox = np.full(n_seconds, 1, dtype=np.int8)
    orden = np.argsort(t_pkts, kind='stable')
    t_sorted = t_pkts[orden]
    p_sorted = p_pkts[orden]

    siguiente_prio = 1
    siguiente_t = n_seconds + horizonte_max + 1
    j = len(t_sorted) - 1
    for t in range(n_seconds - 1, -1, -1):
        while j >= 0 and t_sorted[j] >= t:
            siguiente_t = t_sorted[j]
            siguiente_prio = p_sorted[j]
            j -= 1
        if siguiente_t - t <= horizonte_max:
            prio_prox[t] = siguiente_prio
        else:
            prio_prox[t] = 1
    return prio_prox

class VentanaPER:
    __slots__ = ('n', 'buffer', 'suma')
    def __init__(self, n=N_PER_PKTS):
        self.n = n; self.buffer = []; self.suma = 0
    def registrar(self, perdido):
        v = 1 if perdido else 0
        self.buffer.append(v); self.suma += v
        if len(self.buffer) > self.n:
            self.suma -= self.buffer.pop(0)
    def per(self):
        return self.suma / len(self.buffer) if self.buffer else 0.0
   
    def completa(self):
        return len(self.buffer) >= self.n
    
    def reiniciar(self):
        self.buffer = []; self.suma = 0

def prob_perdida_sat(elev_deg):
    en = np.clip((elev_deg - ELEV_MIN_DEG) / (ELEV_MAX_DEG - ELEV_MIN_DEG), 0, 1)
    return float(P_PERDIDA_ELEV_MIN * (1.0 - en))

def prob_perdida_terrestre(rssi_dbm, margen_db=None):
    if margen_db is None:
        margen_db = PER_SOFT_MARGEN_DB
    if margen_db <= 0:
        return 0.0
    return float(np.clip((RSSI_MIN + margen_db - rssi_dbm) / margen_db, 0.0, 1.0))

def precalcular_visibilidad_ntn(n_sats, n_seconds=TIEMPO_TOTAL_S, raan_span_deg=None):
    if raan_span_deg is None:
        raan_span_deg = RAAN_SPAN_DEG
    mu=398600.4418; a=R_TIERRA_KM+H_KM
    T_orb=2*np.pi*np.sqrt(a**3/mu); omega=7.2921150e-5
    n_p=max(1,int(np.sqrt(n_sats))); spx=int(np.ceil(n_sats/n_p))
    lat=np.radians(LAT_OBS_DEG); lon=np.radians(LON_OBS_DEG)
    inc=np.radians(INC_DEG)
    raans=[]; fases=[]
    for p in range(n_p):
        for s in range(spx):
            if p*spx+s>=n_sats: break
            raans.append(np.radians(p*raan_span_deg/n_p))
            fases.append(s*(360.0/spx))
    raans=np.array(raans); fases=np.array(fases)
    tv=np.arange(n_seconds,dtype=np.float64)
    gmst=(omega*tv)%(2*np.pi); lei=lon+gmst
    nx=np.cos(lat)*np.cos(lei); ny=np.cos(lat)*np.sin(lei)
    nz=np.full(n_seconds,np.sin(lat))
    xo=R_TIERRA_KM*nx; yo=R_TIERRA_KM*ny; zo=R_TIERRA_KM*np.sin(lat)
    me=np.full(n_seconds,-90.0)
    for sid in range(len(raans)):
        u=np.radians((fases[sid]+360.0*tv/T_orb)%360.0)
        xe=a*(np.cos(raans[sid])*np.cos(u)-np.sin(raans[sid])*np.sin(u)*np.cos(inc))
        ye=a*(np.sin(raans[sid])*np.cos(u)+np.cos(raans[sid])*np.sin(u)*np.cos(inc))
        ze=a*(np.sin(u)*np.sin(inc))
        dx=xe-xo; dy=ye-yo; dz=ze-zo
        r=np.sqrt(dx**2+dy**2+dz**2)
        dot=(dx*nx+dy*ny+dz*nz)/r
        me=np.maximum(me,np.degrees(np.arcsin(np.clip(dot,-1,1))))
    vis=me>=ELEV_MIN_DEG; elev=me.astype(np.float32)
    tr=np.zeros(n_seconds,dtype=np.float32)
    for t in range(n_seconds-1,-1,-1):
        if vis[t]:
            tr[t]=1.0 if (t==n_seconds-1 or not vis[t+1]) else tr[t+1]+1.0
    return vis, elev, tr

def lambda_hora(h):
    if 0<=h<6: return 0.15/3600
    elif 6<=h<20: return 0.45/3600
    else: return 0.20/3600

def generar_fallas_nh(n, rng, hora_inicio_h=None):
    if hora_inicio_h is None:
        hora_inicio_h = HORA_INICIO_H
    LMAX=0.45/3600; fallas=[]; t=0
    while t<n:
        dt=max(1, int(rng.exponential(1.0/LMAX))); t+=dt
        if t>=n: break
        if rng.uniform()<lambda_hora(((t+hora_inicio_h*3600)%86400)/3600)/LMAX:
            dur=max(1, int(rng.exponential(MU_DURACION_S)))
            fallas.append((t, min(t+dur,n)))
    return fallas

def generar_rssi_terrestre(n, seed, hora_inicio_h=None, rampa_falla_s=None):
    if rampa_falla_s is None:
        rampa_falla_s = RAMPA_FALLA_S
    rng    = np.random.default_rng(seed)
    pl_det = RSSI_0 - 10 * N_PATH * np.log10(D_BS_KM / D0_KM)
    sr     = rng.normal(0, SIGMA_SHADOW, n)
    
    a1     = AR1_SHADOW
    shadow = np.empty(n)
    shadow[0] = sr[0]
    if n > 1:
        shadow[1:], _ = lfilter([np.sqrt(1.0 - a1 ** 2)], [1.0, -a1], sr[1:],
                                zi=[a1 * shadow[0]])
    rssi   = np.full(n, pl_det) + shadow
    for t0, t1 in generar_fallas_nh(n, rng, hora_inicio_h):
        caida = rng.normal(-15, 3, t1 - t0)
        if rampa_falla_s > 0:   # [CAMBIO A2] entrada progresiva (0 = escalon original)
            caida = caida * np.minimum(1.0, (np.arange(t1 - t0) + 1.0) / rampa_falla_s)
        rssi[t0:t1] += caida
    return rssi

_x      = np.arange(N_WINDOW, dtype=np.float64)
_x_mean = _x.mean()
_denom  = np.sum((_x - _x_mean) ** 2)

class VentanaLineal:
    __slots__ = ('buf', 'idx', 'lleno')
    def __init__(self, n=N_WINDOW):
        self.buf = np.zeros(n, dtype=np.float64)
        self.idx = 0
        self.lleno = False
    def push(self, y):
        self.buf[self.idx] = y
        self.idx = (self.idx + 1) % len(self.buf)
        if self.idx == 0:
            self.lleno = True
    def pendiente(self):
        if not self.lleno:
            return 0.0
        v = np.concatenate((self.buf[self.idx:], self.buf[:self.idx]))
        y_mean = v.mean()
        return float(np.dot(_x - _x_mean, v - y_mean) / _denom)

class HoltTrendPredictor:
    def __init__(self, alpha=0.45, beta=0.20):
        self.alpha=alpha; self.beta=beta
        self.level=None;  self.trend=0.0
    def update(self, y):
        if self.level is None:
            self.level=y; return y
        p=self.level
        self.level=self.alpha*y+(1-self.alpha)*(self.level+self.trend)
        self.trend=self.beta*(self.level-p)+(1-self.beta)*self.trend
        return self.level
    def forecast(self, h):
        return (self.level+h*self.trend) if self.level is not None else np.nan

def energia_reactivo_ntn(rng, u=None):
    t_lat   = (LAT_NTN_REACT_MIN_S + u * (LAT_NTN_REACT_MAX_S - LAT_NTN_REACT_MIN_S)
               if u is not None else rng.uniform(LAT_NTN_REACT_MIN_S, LAT_NTN_REACT_MAX_S))
    e_total = (I_TX_SAT_MA/1000)*V_BAT*(t_lat+T_EXTRA_REACT_S)*1000
    return float(e_total), float(t_lat)

def energia_proactivo_ntn(rng, u=None):
    t_lat   = (LAT_NTN_PROAC_MIN_S + u * (LAT_NTN_PROAC_MAX_S - LAT_NTN_PROAC_MIN_S)
               if u is not None else rng.uniform(LAT_NTN_PROAC_MIN_S, LAT_NTN_PROAC_MAX_S))
    e_total = (I_TX_SAT_MA/1000)*V_BAT*t_lat*1000
    return float(e_total), float(t_lat)

def t_horizon_prioridad(p):
    return [T_HORIZON_P0, T_HORIZON_P1, T_HORIZON_P2][p]

TERRESTRE, PREPARANDO_NTN, SATELITAL, SIN_ENLACE = (
    'TERRESTRE', 'PREPARANDO_NTN', 'SATELITAL', 'SIN_ENLACE'
)

def simular_una_vez(rssi, modo, seed, vis_arr, elev_arr, trest_arr,
                     t_pkts, p_pkts, mapa_pkts, prioridad_proxima,
                     debug_trace=None, validar=True):
    modo_offset = {'reactivo': 0, 'proactivo_lineal': 1, 'proactivo_holt': 2}[modo]
    ss = np.random.SeedSequence([int(seed), 10_000, modo_offset])
    rng = np.random.default_rng(ss)

    n = len(rssi)
    
    u_loss = u_lat = u_terr = np.empty(0)   
    if USAR_CRN:
        rng_comun = np.random.default_rng(np.random.SeedSequence([int(seed), 20_000]))
        u_loss = rng_comun.uniform(size=len(t_pkts))   # perdida satelital por paquete
        u_lat  = rng_comun.uniform(size=n)             # latencia de handover por instante de disparo
        u_terr = rng_comun.uniform(size=len(t_pkts))   
    es_proactivo = modo in ('proactivo_lineal', 'proactivo_holt')

    estado = TERRESTRE
    prep: Any = None   

    ultimo_ho          = -9999   
    t_ultimo_retorno   = -9999   
    t_ultimo_retorno_ntn = -9999   
    ping_pongs_ntn     = 0
    contador_estable   = 0

    latencias_seamless = []
    latencias_lossy    = []
    energia_eventos    = 0.0
    energia_abortada   = 0.0
    energia_monitor    = 0.0
    downtime_s         = 0.0

    handovers            = 0
    handovers_seamless    = 0
    handovers_lossy       = 0
    retornos_planificados = 0
    retornos_emergencia   = 0   
    retornos_recuperacion_sin_enlace = 0  
    intentos_abortados    = 0
    ping_pongs            = 0

    activaciones_t_star = 0
    activaciones_rssi   = 0
    activaciones_per    = 0

    seg_terrestre = seg_preparando = seg_satelital = seg_sin_enlace = 0

    total_P    = [int((p_pkts == i).sum()) for i in range(3)]
    perdidos_P = [0, 0, 0]
    pkts_totales  = len(t_pkts)
    pkts_perdidos = 0
    pkts_perdidos_terrestre = 0
    pkts_perdidos_satelital = 0
    pkts_perdidos_handover  = 0   

    ventana_per = VentanaPER(N_PER_PKTS)
    vlineal = VentanaLineal(N_WINDOW)
    holt    = HoltTrendPredictor()
    energia_acum_curve = []

    for t in range(n):
        rssi_t      = rssi[t]
        leo_visible = bool(vis_arr[t])
        elev_t      = float(elev_arr[t])
        t_restante  = float(trest_arr[t])

        energia_monitor += E_MON_POR_PASO
        if t % 60 == 0:
            energia_acum_curve.append(energia_eventos + energia_monitor)

        vlineal.push(rssi_t)
        holt.update(rssi_t)
        beta_lin  = vlineal.pendiente()
        beta_holt = holt.trend
       
        if modo == 'proactivo_lineal':
            beta = beta_lin
        elif modo == 'proactivo_holt':
            beta = beta_holt
        else:
            beta = 0.0

        estado_tick = estado

        if estado_tick == TERRESTRE:
            seg_terrestre += 1
            canal = 'terrestre'
        elif estado_tick == PREPARANDO_NTN:
            seg_preparando += 1
            canal = 'terrestre' if prep['seamless'] else 'sin_enlace'
        elif estado_tick == SATELITAL:
            seg_satelital += 1
            canal = 'satelital'
        else: 
            seg_sin_enlace += 1
            canal = 'sin_enlace'

        if canal == 'terrestre':
            disponible = rssi_t >= RSSI_MIN
        elif canal == 'satelital':
            disponible = leo_visible
        else:  # sin_enlace
            disponible = False

        if not disponible:
            downtime_s += T_S

        if t in mapa_pkts:
            for pkt_idx in mapa_pkts[t]:
                prioridad = int(p_pkts[pkt_idx])
                perdido = False

                if canal == 'terrestre':
                    perdido = not disponible 
                    if (not perdido) and PER_SOFT_MARGEN_DB > 0:   
                        u_e = u_terr[pkt_idx] if USAR_CRN else rng.uniform()
                        perdido = u_e < prob_perdida_terrestre(rssi_t)
                    if perdido:
                        pkts_perdidos_terrestre += 1
                    ventana_per.registrar(perdido)

                elif canal == 'satelital':
                    if not leo_visible:
                        perdido = True
                        pkts_perdidos_handover += 1
                    elif (u_loss[pkt_idx] if USAR_CRN else rng.uniform()) < prob_perdida_sat(elev_t):
                        perdido = True
                        pkts_perdidos_satelital += 1

                else:  
                    perdido = True
                    pkts_perdidos_handover += 1

                if perdido:
                    pkts_perdidos += 1
                    perdidos_P[prioridad] += 1

        per_actual = ventana_per.per()

        if estado == TERRESTRE or estado == SIN_ENLACE:
            if estado == SIN_ENLACE and rssi_t >= RSSI_MIN and (t - ultimo_ho) >= COOLDOWN_HO:
                estado = TERRESTRE
                retornos_recuperacion_sin_enlace += 1
                ultimo_ho = t
                t_ultimo_retorno = t
                ventana_per.reiniciar()   
                contador_estable = 0
            elif estado == TERRESTRE and rssi_t < RSSI_MIN and not leo_visible:
                estado = SIN_ENLACE
            elif leo_visible and (t - ultimo_ho) >= COOLDOWN_HO:
                disparar = False
                motivo = None

                if not es_proactivo:
                    if rssi_t < RSSI_MIN:
                        disparar = True
                        motivo = 'rssi'
                else:
                    tiempo_sesion_min = LAT_NTN_PROAC_MAX_S + 2
                    if t_restante >= tiempo_sesion_min:
                        prio_prox = int(prioridad_proxima[t])
                        t_hor = t_horizon_prioridad(prio_prox)
                        t_star = ((rssi_t - RSSI_MIN) / abs(beta)
                                   if beta < -1e-6 else np.inf)
                        cond_t_star = t_star <= t_hor
                        cond_rssi   = rssi_t < RSSI_MIN
                        cond_per    = ventana_per.completa() and per_actual >= PER_MAX 
                        if cond_t_star or cond_rssi or cond_per:
                            disparar = True
                            motivo = 't_star' if cond_t_star else (
                                     'rssi' if cond_rssi else 'per')
                if disparar:
                    if validar:
                        assert (t - ultimo_ho) >= COOLDOWN_HO, \
                            "violación de cooldown en un nuevo disparo hacia NTN"
                    if validar and motivo == 'per':
                        assert ventana_per.completa(), "PER usado como disparador con ventana incompleta"
                    seamless = rssi_t >= RSSI_MIN
                    u_t = float(u_lat[t]) if USAR_CRN else None
                    if not es_proactivo:
                        e_ho, t_lat = energia_reactivo_ntn(rng, u_t)
                    else:
                        e_ho, t_lat = energia_proactivo_ntn(rng, u_t)
                    if t_ultimo_retorno >= 0 and (t - t_ultimo_retorno) < PING_PONG_WINDOW_S:
                        ping_pongs += 1
                    
                    if t_ultimo_retorno_ntn >= 0 and (t - t_ultimo_retorno_ntn) < PING_PONG_WINDOW_S:
                        ping_pongs_ntn += 1

                    duracion_ticks = int(np.ceil(t_lat))
                    prep = dict(
                        t_inicio=t, t_fin=t + duracion_ticks,
                        seamless=seamless, e_ho=e_ho, t_lat=t_lat,
                        duracion_ticks=max(duracion_ticks, 1),
                        motivo=motivo,
                    )
                    estado = PREPARANDO_NTN
                    ultimo_ho = t
                    if motivo == 't_star': activaciones_t_star += 1
                    elif motivo == 'rssi': activaciones_rssi += 1
                    elif motivo == 'per':  activaciones_per += 1

        elif estado == PREPARANDO_NTN:
            if not leo_visible:
                elapsed = t - prep['t_inicio'] + 1
                frac = min(1.0, elapsed / prep['duracion_ticks'])
                e_parcial = prep['e_ho'] * frac
                energia_abortada += e_parcial
                intentos_abortados += 1
                if rssi_t >= RSSI_MIN:
                    estado = TERRESTRE
                else:
                    estado = SIN_ENLACE
                ultimo_ho = t
                prep = None

            elif t >= prep['t_fin']:
                handovers += 1
                energia_eventos += prep['e_ho']
                if prep['seamless']:
                    handovers_seamless += 1
                    latencias_seamless.append(prep['t_lat'] * 1000)
                else:
                    handovers_lossy += 1
                    latencias_lossy.append(prep['t_lat'] * 1000)
                estado = SATELITAL
                contador_estable = 0
                prep = None

        elif estado == SATELITAL:
            if not leo_visible:
                if rssi_t >= RSSI_MIN and (t - ultimo_ho) >= COOLDOWN_HO:
                    estado = TERRESTRE
                    retornos_emergencia += 1 
                    ultimo_ho = t
                    t_ultimo_retorno = t
                    t_ultimo_retorno_ntn = t
                    ventana_per.reiniciar()   
                    contador_estable = 0
                else:
                    estado = SIN_ENLACE
            else:
                if rssi_t > RSSI_RECOV and beta >= -1e-6:
                    contador_estable += 1
                else:
                    contador_estable = 0
                if (contador_estable >= DWELL_RETORNO_S and
                        (t - ultimo_ho) >= COOLDOWN_HO):
                    if validar:
                        assert contador_estable >= DWELL_RETORNO_S
                        assert (t - ultimo_ho) >= COOLDOWN_HO, \
                            "violación de cooldown en un retorno planificado"
                    estado = TERRESTRE
                    retornos_planificados += 1
                    ultimo_ho = t
                    t_ultimo_retorno = t
                    t_ultimo_retorno_ntn = t
                    ventana_per.reiniciar() 
                    contador_estable = 0

        if debug_trace is not None:
            debug_trace.setdefault('log', [])
            if estado != estado_tick or estado_tick in (PREPARANDO_NTN,):
                debug_trace['log'].append(dict(
                    t=t, estado_antes=estado_tick, estado_despues=estado,
                    rssi=float(rssi_t), leo_visible=leo_visible,
                    elev=elev_t, t_restante=t_restante,
                    beta_lin=float(beta_lin), beta_holt=float(beta_holt),
                    per_actual=float(per_actual),
                ))

        if validar:
            assert estado in (TERRESTRE, PREPARANDO_NTN, SATELITAL, SIN_ENLACE)
    L_seamless = float(np.mean(latencias_seamless)) if latencias_seamless else np.nan
    L_lossy    = float(np.mean(latencias_lossy)) if latencias_lossy else np.nan
    todas_lat  = latencias_seamless + latencias_lossy
    L_t        = float(np.mean(todas_lat)) if todas_lat else np.nan

    PLR     = (pkts_perdidos / max(1, pkts_totales)) * 100
    E_HO    = (energia_eventos / handovers) if handovers > 0 else np.nan
    A       = max(0.0, ((n - downtime_s) / n) * 100)
    
    handover_pendiente_fin = 1 if prep is not None else 0
    total_salidas = handovers + intentos_abortados + handover_pendiente_fin
    pp_r    = (ping_pongs / total_salidas * 100) if total_salidas > 0 else np.nan
    pp_ntn_r = (ping_pongs_ntn / total_salidas * 100) if total_salidas > 0 else np.nan
    E_gestion_total = energia_eventos + energia_abortada + energia_monitor

    PLR_P0 = (perdidos_P[0] / max(1, total_P[0])) * 100
    PLR_P1 = (perdidos_P[1] / max(1, total_P[1])) * 100
    PLR_P2 = (perdidos_P[2] / max(1, total_P[2])) * 100

    resultado = dict(
        L_t=L_t, L_seamless=L_seamless, L_lossy=L_lossy,
        latencias_ms=list(latencias_seamless) + list(latencias_lossy),   
        PLR=PLR, E_HO=E_HO, A=A, ping_pong=pp_r, E_total=E_gestion_total,
        PLR_P0=PLR_P0, PLR_P1=PLR_P1, PLR_P2=PLR_P2,
        energia_acum_curve=energia_acum_curve,
        handovers=handovers, handovers_seamless=handovers_seamless,
        handovers_lossy=handovers_lossy,
        retornos_planificados=retornos_planificados,
        retornos_emergencia=retornos_emergencia,
        retornos_recuperacion_sin_enlace=retornos_recuperacion_sin_enlace,
        intentos_abortados=intentos_abortados, ping_pongs=ping_pongs,
        ping_pong_ntn=pp_ntn_r, ping_pongs_ntn=ping_pongs_ntn,
        handover_pendiente_fin=handover_pendiente_fin,
        activaciones_t_star=activaciones_t_star,
        activaciones_rssi=activaciones_rssi, activaciones_per=activaciones_per,
        seg_terrestre=seg_terrestre, seg_preparando=seg_preparando,
        seg_satelital=seg_satelital, seg_sin_enlace=seg_sin_enlace,
        pkts_totales=pkts_totales, pkts_perdidos=pkts_perdidos,
        pkts_perdidos_terrestre=pkts_perdidos_terrestre,
        pkts_perdidos_satelital=pkts_perdidos_satelital,
        pkts_perdidos_handover=pkts_perdidos_handover,
        downtime_s=downtime_s, energia_eventos=energia_eventos,
        energia_abortada=energia_abortada, energia_monitor=energia_monitor,
    )

    if validar:
        assert 0 <= resultado['PLR'] <= 100
        assert 0 <= resultado['A'] <= 100
        assert np.isnan(resultado['ping_pong']) or (0 <= resultado['ping_pong'] <= 100)
        assert pkts_perdidos <= pkts_totales
        assert energia_eventos >= 0 and energia_abortada >= 0
        assert sum(perdidos_P) == pkts_perdidos, \
            f"PLR por prioridad inconsistente: {sum(perdidos_P)} != {pkts_perdidos}"
        assert ping_pongs <= handovers + intentos_abortados + handover_pendiente_fin
        assert ping_pongs_ntn <= ping_pongs, "ping-pong estricto no puede superar al original"
        assert seg_terrestre + seg_preparando + seg_satelital + seg_sin_enlace == n
        
        assert pkts_perdidos_terrestre + pkts_perdidos_satelital + pkts_perdidos_handover == pkts_perdidos, \
            "cada paquete perdido debe pertenecer a exactamente una causa"
        assert activaciones_t_star + activaciones_rssi + activaciones_per == \
            handovers + intentos_abortados + handover_pendiente_fin, \
            "cada disparo hacia NTN debe terminar completado, abortado o pendiente al fin del horizonte"
        assert abs(energia_monitor - n * E_MON_POR_PASO) <= 1e-6 * max(1.0, n * E_MON_POR_PASO)
        assert handovers == handovers_seamless + handovers_lossy
        todas = latencias_seamless + latencias_lossy
        if todas:
            lo, hi = ((LAT_NTN_REACT_MIN_S, LAT_NTN_REACT_MAX_S) if not es_proactivo
                      else (LAT_NTN_PROAC_MIN_S, LAT_NTN_PROAC_MAX_S))
            assert all(lo * 1000 - 1 <= l <= hi * 1000 + 1 for l in todas), \
                f"latencia fuera de rango para modo={modo}: {todas}"
    return resultado

def bootstrap_ci_vec(data, n_boot=1000, ci=0.95, seed=0):
    data = np.asarray(data, dtype=np.float64)
    data = data[~np.isnan(data)]
    if len(data) == 0:
        return (float('nan'), float('nan'), float('nan'))
    
    if len(data) < 2:
        return (float(data.mean()), float('nan'), float('nan'))
    rng   = np.random.default_rng(seed)
    idx   = rng.integers(0, len(data), size=(n_boot, len(data)))
    boots = data[idx].mean(axis=1)
    alpha = (1 - ci) / 2
    return (float(data.mean()),
            float(np.percentile(boots, 100 * alpha)),
            float(np.percentile(boots, 100 * (1 - alpha))))


def bootstrap_ci_diferencia_pareada(a, b, n_boot=1000, ci=0.95, seed=0):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    assert len(a) == len(b)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return (float('nan'), float('nan'), float('nan'))
    d = a - b
    if len(d) < 2:   
        return (float(d.mean()), float('nan'), float('nan'))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    alpha = (1 - ci) / 2
    return (float(d.mean()),
            float(np.percentile(boots, 100 * alpha)),
            float(np.percentile(boots, 100 * (1 - alpha))))


def holm_bonferroni(p_values):
    p = np.asarray(p_values, dtype=np.float64)
   
    adj = np.full(len(p), np.nan)
    validos = np.where(~np.isnan(p))[0]
    m = len(validos)
    if m == 0:
        return adj
    order = validos[np.argsort(p[validos], kind='stable')]
    running_max = 0.0
    for i, idx in enumerate(order):
        val = (m - i) * p[idx]
        running_max = max(running_max, val)
        adj[idx] = min(running_max, 1.0)
    return adj

def test_pareado(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) < 2:
        return float('nan'), float('nan')
    _, t_p = scipy_stats.ttest_rel(a, b)
    d = a - b
    if np.allclose(d, 0):
        w_p = 1.0
    else:
        try:
            _, w_p = scipy_stats.wilcoxon(a, b)
        except ValueError:
            w_p = np.nan
    return float(np.asarray(t_p)), float(np.asarray(w_p))
MODOS = ['reactivo', 'proactivo_lineal', 'proactivo_holt']
NOMBRES_MODO = {'reactivo': 'Reactivo', 'proactivo_lineal': 'Proactivo Lineal', 'proactivo_holt': 'Proactivo Holt'}
METRICAS_PRINCIPALES = ['L_t', 'PLR', 'E_HO', 'A', 'ping_pong', 'E_total']
NOMBRES_METRICA = {'L_t': 'L_t (ms)', 'PLR': 'PLR (%)', 'E_HO': 'E_HO (mJ)',
                    'A': 'Disponibilidad A (%)', 'ping_pong': 'Ping-Pong (%)',
                    'E_total': 'E_gestión_total (mJ)',
                    'ping_pong_ntn': 'Ping-Pong estricto (%)'}   
METRICAS_TABLA = METRICAS_PRINCIPALES + ['ping_pong_ntn']
PARES_COMPARACION = [('reactivo', 'proactivo_lineal'), ('reactivo', 'proactivo_holt'),
                     ('proactivo_lineal', 'proactivo_holt')]

METRICAS_POR_CONSTRUCCION = ('L_t', 'E_HO')
N_MIN_PARES = 6  
FIG_DIR = 'figuras'

DARK = "#0d1117"; PANEL = "#161b22"; GRID = "#21262d"
SPINE = "#30363d"; TXT = "#e6edf3"; AX = "#8b949e"
C_MODO = {'reactivo': "#d62728", 'proactivo_lineal': "#f0883e", 'proactivo_holt': "#1f77b4"}
LEG = dict(facecolor=GRID, edgecolor=SPINE, labelcolor=TXT, fontsize=9)

def _estilo(ax):
    ax.set_facecolor(PANEL); ax.tick_params(colors=AX)
    ax.xaxis.label.set_color(AX); ax.yaxis.label.set_color(AX)
    for sp in ax.spines.values(): sp.set_edgecolor(SPINE)
    ax.grid(True, color=GRID, linewidth=0.7)

def _ci_o_nan(datos, escenario, modo, metrica):
    v = vector(datos[escenario], modo, metrica)
    n_validos = int(np.sum(~np.isnan(v)))
    mean, lo, hi = bootstrap_ci_vec(v, n_boot=N_BOOTSTRAP)
    return mean, lo, hi, n_validos

def graficar_comparacion_metricas(resultados, escenarios, mostrar=True):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.patch.set_facecolor(DARK); axes = axes.flatten()
    x_pos = np.arange(len(escenarios))
    width = 0.8 / len(MODOS)

    for pi, metrica in enumerate(METRICAS_PRINCIPALES):
        ax = axes[pi]; _estilo(ax)
        for i, modo in enumerate(MODOS):
            offset = (i - (len(MODOS) - 1) / 2) * width
            medias, los, his, ns = [], [], [], []
            for esc in escenarios:
                m, lo, hi, n_validos = _ci_o_nan(resultados, esc, modo, metrica)
                medias.append(m); los.append(lo); his.append(hi); ns.append(n_validos)
            medias = np.array(medias)
            sin_datos = np.isnan(medias)

            xs_ok = x_pos[~sin_datos] + offset
            if len(xs_ok) > 0:
                m_ok = medias[~sin_datos]
                lo_ok = np.array(los)[~sin_datos]
                hi_ok = np.array(his)[~sin_datos]
                err_lo = np.nan_to_num(np.clip(m_ok - lo_ok, 0, None), nan=0.0)  
                err_hi = np.nan_to_num(np.clip(hi_ok - m_ok, 0, None), nan=0.0)
                bars = ax.bar(xs_ok, m_ok, width, color=C_MODO[modo], alpha=0.85,
                               label=NOMBRES_MODO[modo])
                ax.errorbar(xs_ok, m_ok, yerr=[err_lo, err_hi], fmt="none",
                            capsize=4, ecolor=AX, lw=1.1)
                for xb, mv, n_validos in zip(xs_ok, m_ok,
                                              [n for n, s in zip(ns, sin_datos) if not s]):
                    etiqueta = f"{mv:.2f}" + (f"\n(n={n_validos})" if n_validos <= 2 else "")
                    ax.text(xb, mv, etiqueta, ha="center",
                            va="bottom" if mv >= 0 else "top", color=TXT, fontsize=7)

            xs_bad = x_pos[sin_datos] + offset
            for xb in xs_bad:
                ax.text(xb, 0, "sin\ndatos", ha="center", va="bottom",
                        color=AX, fontsize=7, style='italic')

        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"N={e}" for e in escenarios], color=TXT)
        ax.set_title(NOMBRES_METRICA[metrica], color=TXT, fontsize=11, pad=6)
        ax.axhline(0, color=SPINE, lw=0.8)
        if pi == 0: ax.legend(**LEG)

    plt.suptitle("Algoritmo — Reactivo vs Proactivo (Lineal/Holt) — IC 95% bootstrap\n"
                 "(corrida de desarrollo/validación)",
                 color=TXT, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(f"{FIG_DIR}/fig1_comparacion.png", dpi=150, bbox_inches="tight", facecolor=DARK)
    if mostrar:
        plt.show()
    plt.close(fig)


def graficar_cdf_latencia(resultados, escenarios, mostrar=True):
    """Fig 2: CDF de la latencia de CADA handover completado (se agregan las latencias individuales
    de todas las realizaciones). [CAMBIO G] El original graficaba la CDF de L_t, que es la MEDIA por
    realizacion: no es una distribucion de latencias de handover. Si el resultado no trae
    'latencias_ms' (pickles antiguos) se recurre a las medias, indicandolo en la leyenda."""
    fig, axes = plt.subplots(1, len(escenarios), figsize=(6 * len(escenarios), 5), squeeze=False)
    fig.patch.set_facecolor(DARK)
    for idx, esc in enumerate(escenarios):
        ax = axes[0][idx]; _estilo(ax)
        for modo in MODOS:
            runs = resultados[esc][modo]
            if all('latencias_ms' in r for r in runs):
                v = np.array([x for r in runs for x in r['latencias_ms']], dtype=np.float64)
                unidad = "handovers"
            else:
                v = vector(resultados[esc], modo, 'L_t')
                v = v[~np.isnan(v)]
                unidad = "medias por realizacion"
            if len(v) == 0:
                ax.text(0.5, 0.5, f"{NOMBRES_MODO[modo]}: sin datos",
                        transform=ax.transAxes, ha='center', color=C_MODO[modo], fontsize=9)
                continue
            sv = np.sort(v); cdf = np.arange(1, len(sv) + 1) / len(sv)
            marker = 'o' if len(sv) <= 3 else None  
            ax.plot(sv, cdf, color=C_MODO[modo], lw=2.0, marker=marker, markersize=4,
                    label=f"{NOMBRES_MODO[modo]} (n={len(sv)} {unidad})")
        ax.set_xlabel("L_t (ms)", color=AX); ax.set_ylabel("CDF", color=AX)
        ax.set_title(f"N={esc}", color=TXT, fontsize=11, pad=6)
        ax.legend(**LEG)
    plt.suptitle("CDF de latencia por handover completado (agregado de las realizaciones)\n"
                 "la latencia proviene de rangos asumidos por método, no es un resultado independiente",
                 color=TXT, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(f"{FIG_DIR}/fig2_cdf_latencia.png", dpi=150, bbox_inches="tight", facecolor=DARK)
    if mostrar:
        plt.show()
    plt.close(fig)

def graficar_plr_prioridad(resultados, escenarios, mostrar=True):
    """Fig 3: PLR por prioridad. PLR_P0/P1/P2."""
    fig, axes = plt.subplots(1, len(escenarios), figsize=(6 * len(escenarios), 5), squeeze=False)
    fig.patch.set_facecolor(DARK)
    x3 = np.arange(3); w3 = 0.8 / len(MODOS); plab = ["P0\nAlta", "P1\nMedia", "P2\nBaja"]
    for idx, esc in enumerate(escenarios):
        ax = axes[0][idx]; _estilo(ax)
        for i, modo in enumerate(MODOS):
            offset = (i - (len(MODOS) - 1) / 2) * w3
            vals = [np.mean(vector(resultados[esc], modo, f'PLR_{p}')) for p in ['P0', 'P1', 'P2']]
            ax.bar(x3 + offset, vals, w3, color=C_MODO[modo], alpha=0.85, label=NOMBRES_MODO[modo])
        ax.set_xticks(x3); ax.set_xticklabels(plab, color=TXT)
        ax.set_ylabel("PLR (%)", color=AX)
        ax.set_title(f"N={esc}", color=TXT, fontsize=11, pad=6)
        if idx == 0: ax.legend(**LEG)
    plt.suptitle("PLR por clase de prioridad", color=TXT, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(f"{FIG_DIR}/fig3_plr_prioridad.png", dpi=150, bbox_inches="tight", facecolor=DARK)
    if mostrar:
        plt.show()
    plt.close(fig)

def graficar_estados(resultados, escenarios, mostrar=True):
    """Fig 4: reparto del tiempo entre los 4 estados de la máquina."""
    campos = ['seg_terrestre', 'seg_preparando', 'seg_satelital', 'seg_sin_enlace']
    etiquetas = ['Terrestre', 'Preparando NTN', 'Satelital', 'Sin enlace']
    colores = ['#3fb950', '#f0883e', '#1f77b4', '#d62728']

    fig, axes = plt.subplots(1, len(escenarios), figsize=(6 * len(escenarios), 5), squeeze=False)
    fig.patch.set_facecolor(DARK)
    for idx, esc in enumerate(escenarios):
        ax = axes[0][idx]; _estilo(ax)
        bottom = np.zeros(len(MODOS))
        xp = np.arange(len(MODOS))
        horizonte = TIEMPO_TOTAL_S
        for campo, etq, col in zip(campos, etiquetas, colores):
            vals = np.array([np.mean(vector(resultados[esc], m, campo)) for m in MODOS]) / horizonte * 100
            ax.bar(xp, vals, bottom=bottom, color=col, alpha=0.9, label=etq)
            bottom += vals
        ax.set_xticks(xp); ax.set_xticklabels([NOMBRES_MODO[m] for m in MODOS], color=TXT, rotation=10)
        ax.set_ylabel("% del horizonte simulado", color=AX)
        ax.set_title(f"N={esc}", color=TXT, fontsize=11, pad=6)
        if idx == 0: ax.legend(**LEG, loc='upper left', bbox_to_anchor=(0, -0.18), ncol=2)
    plt.suptitle("Reparto del tiempo entre los 4 estados de la máquina",
                 color=TXT, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(f"{FIG_DIR}/fig4_estados.png", dpi=150, bbox_inches="tight", facecolor=DARK)
    if mostrar:
        plt.show()
    plt.close(fig)

def graficar_resultados(resultados, escenarios, mostrar=True):
    """Punto de entrada único: genera las 4 figuras, las guarda en
    FIG_DIR y las muestra (mostrar=True, por defecto)."""
    graficar_comparacion_metricas(resultados, escenarios, mostrar=mostrar)
    graficar_cdf_latencia(resultados, escenarios, mostrar=mostrar)
    graficar_plr_prioridad(resultados, escenarios, mostrar=mostrar)
    graficar_estados(resultados, escenarios, mostrar=mostrar)
    print(f"\n  Figuras guardadas en {FIG_DIR}/: fig1_comparacion.png, "
          f"fig2_cdf_latencia.png, fig3_plr_prioridad.png, fig4_estados.png")

def comparar_modos_pareado(datos, metricas=None, pares=None, n_min=None, n_boot=None):
    """[CAMBIO G] Usa las funciones estadisticas ya implementadas (bootstrap pareado, t y Wilcoxon
    pareados, Holm) que el programa principal no invocaba. Las realizaciones estan pareadas por semilla
    (mismo RSSI, trafico y fallas en los tres modos). Se emparejan solo las semillas con valor valido en
    ambos modos (L_t, E_HO y ping_pong son NaN sin handovers). Con menos de n_min pares NO se infiere.
    Holm se aplica por separado a los p de Wilcoxon y de t sobre TODAS las comparaciones evaluables.
    Devuelve una lista de dicts (una por metrica x par)."""
    metricas = METRICAS_TABLA if metricas is None else metricas
    pares    = PARES_COMPARACION if pares is None else pares
    n_min    = N_MIN_PARES if n_min is None else n_min
    n_boot   = N_BOOTSTRAP if n_boot is None else n_boot
    filas = []
    for metrica in metricas:
        for a, b in pares:
            va = vector(datos, a, metrica); vb = vector(datos, b, metrica)
            n_pares = int(np.sum(~(np.isnan(va) | np.isnan(vb))))
            fila = dict(metrica=metrica, a=a, b=b, n_pares=n_pares, dif=np.nan, lo=np.nan, hi=np.nan,
                        p_t=np.nan, p_w=np.nan, suficiente=n_pares >= n_min)
            if n_pares >= n_min:
                fila['dif'], fila['lo'], fila['hi'] = bootstrap_ci_diferencia_pareada(va, vb, n_boot=n_boot)
                fila['p_t'], fila['p_w'] = test_pareado(va, vb)
            filas.append(fila)
    adj_w = holm_bonferroni([f['p_w'] for f in filas])
    adj_t = holm_bonferroni([f['p_t'] for f in filas])
    for f, aw, at in zip(filas, adj_w, adj_t):
        f['p_w_holm'] = float(aw); f['p_t_holm'] = float(at)
    return filas


def imprimir_comparaciones(filas):
    print("\n  Comparaciones pareadas por semilla (A - B), IC95% bootstrap pareado; p con Holm sobre "
          f"{sum(1 for f in filas if f['suficiente'])} pruebas evaluables")
    print(f"  {'Metrica':<24}{'A - B':<34}{'n':>4}{'dif media [IC95%]':>34}{'p_W(Holm)':>11}{'p_t(Holm)':>11}")
    for f in filas:
        nombre = f"{NOMBRES_MODO[f['a']]} - {NOMBRES_MODO[f['b']]}"
        marca = ' †' if f['metrica'] in METRICAS_POR_CONSTRUCCION else ''
        if not f['suficiente']:
            print(f"  {NOMBRES_METRICA[f['metrica']]:<24}{nombre:<34}{f['n_pares']:>4}"
                  f"{'n insuficiente: no se infiere':>34}{'-':>11}{'-':>11}")
            continue
        ic = f"{f['dif']:.2f} [{f['lo']:.2f}, {f['hi']:.2f}]"
        print(f"  {NOMBRES_METRICA[f['metrica']]:<24}{nombre:<34}{f['n_pares']:>4}{ic:>34}"
              f"{f['p_w_holm']:>11.4f}{f['p_t_holm']:>11.4f}{marca}")
    print("  † diferencia determinada por construccion (rangos de latencia asumidos): no es evidencia del algoritmo.")


def worker(args):
    seed, vis_arr, elev_arr, trest_arr = args
    seed_pkts = BASE_SEED_PKTS + seed
    t_pkts, p_pkts = generar_paquetes_tx(seed_pkts)
    mapa_pkts = construir_mapa_pkts(t_pkts)
    prio_prox = construir_prioridad_proxima(t_pkts, p_pkts, TIEMPO_TOTAL_S)
    rssi = generar_rssi_terrestre(TIEMPO_TOTAL_S, seed)
    out = {}
    for modo in MODOS:
        out[modo] = simular_una_vez(rssi, modo, seed, vis_arr, elev_arr, trest_arr,
                                     t_pkts, p_pkts, mapa_pkts, prio_prox, validar=True)
    return seed, out

def vector(datos, modo, campo):
    return np.array([r[campo] for r in datos[modo]], dtype=np.float64)

if __name__ == '__main__':
    print("=" * 72)
    print("  Algoritmo de DESARROLLO/VALIDACIÓN")
    print(f"  TIEMPO_TOTAL_S={TIEMPO_TOTAL_S}s ({TIEMPO_TOTAL_S/3600:.1f}h) | N_SEEDS={N_SEEDS} | "
          f"ESCENARIOS_SATS={ESCENARIOS_SATS} | N_BOOTSTRAP={N_BOOTSTRAP}")
    print("=" * 72)

    n_workers = min(MAX_WORKERS_DEV, os.cpu_count() or 1)
    print(f"\n  workers: min({MAX_WORKERS_DEV}, cpu_count={os.cpu_count()}) = {n_workers}")

    resultados = {}
    for n_sats in ESCENARIOS_SATS:
        t0 = time.time()
        vis, elev, trest = precalcular_visibilidad_ntn(n_sats)
        print(f"\n  N={n_sats}: cobertura={vis.mean()*100:.2f}% (precalculada en {time.time()-t0:.2f}s)")

        args_list = [(seed, vis, elev, trest) for seed in range(N_SEEDS)]
        datos = {m: [None] * N_SEEDS for m in MODOS}
        t0 = time.time()
        if n_workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
                for seed, out in ex.map(worker, args_list):
                    for modo in MODOS:
                        datos[modo][seed] = out[modo]
        else:
            for a in args_list:
                seed, out = worker(a)
                for modo in MODOS:
                    datos[modo][seed] = out[modo]
        print(f"  N={n_sats}: {N_SEEDS} realizaciones en {time.time()-t0:.2f}s")
        resultados[n_sats] = datos

        print(f"\n  {'Métrica':<24}" + "".join(f"{NOMBRES_MODO[m]:>26}" for m in MODOS))
        avisos_n = []
        for metrica in METRICAS_TABLA:
            fila = f"  {NOMBRES_METRICA[metrica]:<24}"
            for m in MODOS:
                v = vector(datos, m, metrica)
                mean, lo, hi = bootstrap_ci_vec(v, n_boot=N_BOOTSTRAP)
                fila += f"  {mean:7.2f}[{lo:.2f},{hi:.2f}]".rjust(26)
                n_val = int(np.sum(~np.isnan(v)))
                if n_val < N_SEEDS:
                    avisos_n.append(f"{NOMBRES_METRICA[metrica]}/{NOMBRES_MODO[m]}: n={n_val}")
            print(fila)
        if avisos_n:   
            print(f"  (valores sobre menos de {N_SEEDS} realizaciones validas; 'nan' en el IC = n<2): "
                  + "; ".join(avisos_n))
        print("  NOTA: L_t y E_HO dependen directamente de los rangos de latencia ASUMIDOS por metodo "
              "(reactivo 10-15 s, proactivo 5-8 s) y E_total es energia de gestion, no consumo total.")
        imprimir_comparaciones(comparar_modos_pareado(datos))

        os.makedirs('resultados_dev', exist_ok=True)
        with open(f'resultados_dev/n{n_sats}_dev.pkl', 'wb') as f:
            pickle.dump(datos, f)
    graficar_resultados(resultados, ESCENARIOS_SATS)

    print("\n" + "=" * 72)
    print("  Corrida de desarrollo completa.")
    print("=" * 72)
