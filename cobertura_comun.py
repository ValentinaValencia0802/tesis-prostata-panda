"""Calcula la cobertura común (MCC a 80 % y 90 %, AURC) y el umbral exploratorio con las salidas de final-c.
Con --kaggle añade la SVM ajustada, si se ejecutó la búsqueda."""
import argparse
import json
from pathlib import Path

import numpy as np

AJUSTADA = "SVM-Poly ajustada"
REDES = ("resnet18", "efficientnet_b0")
B, SEMILLA = 2000, 42
BANDA = np.log(.55 / .45)


def agregar(archivo, prefijo, permitir_pickle=False):
    with np.load(archivo, allow_pickle=permitir_pickle) as d:
        ids, p, y = (d[prefijo + k] for k in ("casos", "p", "y"))
    ids, p = ids.astype(str), p.astype(float)
    if ids.ndim != 1 or ids.shape != p.shape or ids.shape != y.shape or not ids.size:
        raise ValueError(f"Vectores de parches inválidos en {archivo.name}/{prefijo}.")
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)) or not np.isin(y, (0, 1)).all():
        raise ValueError(f"Probabilidades o etiquetas inválidas en {archivo.name}/{prefijo}.")
    if np.intersect1d(ids[y == 0], ids[y == 1]).size:
        raise ValueError(f"Etiquetas contradictorias en {archivo.name}/{prefijo}.")
    orden = np.argsort(ids, kind="stable")
    casos, inicios = np.unique(ids[orden], return_index=True)
    grupos = np.split(p[orden], inicios[1:])
    return casos, np.array([np.quantile(g, .95) for g in grupos]), y[orden[inicios]]


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def metricas(y, pred):
    vn = int(np.sum((y == 0) & ~pred))
    vp = int(np.sum((y == 1) & pred))
    fn = int(np.sum((y == 1) & ~pred))
    fp = int(np.sum((y == 0) & pred))
    producto = (vp + fp) * (vp + fn) * (vn + fp) * (vn + fn)
    return dict(mcc=(vp * vn - fp * fn) / producto**.5 if producto else 0.,
                sens=vp / (vp + fn) if vp + fn else None,
                espec=vn / (vn + fp) if vn + fp else None,
                tasa_error=(fn + fp) / y.size if y.size else None,
                claros=int(y.size), fn=fn, fp=fp, costo=3 * fn + fp)


def muestras_estratificadas(y):
    rng = np.random.default_rng(SEMILLA)
    estratos = [np.flatnonzero(y == clase) for clase in (0, 1)]
    muestras = [rng.choice(ix, size=(B, ix.size), replace=True) for ix in estratos]
    # Restituye el orden de los casos antes del desempate estable por distancia.
    return np.sort(np.concatenate(muestras, axis=1), axis=1, kind="stable")


def cobertura(p, y, umbral, muestras):
    distancia = np.abs(logit(p) - logit(umbral))
    pred = p >= umbral
    orden = np.argsort(-distancia, kind="stable")
    coberturas = np.arange(1, y.size + 1)
    error = np.cumsum((pred != y)[orden]) / coberturas
    orden_boot = np.take_along_axis(
        muestras, np.argsort(-distancia[muestras], axis=1, kind="stable"), axis=1
    )
    filas = {}
    for phi in (.80, .90):
        k = int(np.ceil(phi * y.size))
        idx = orden[:k]
        mcc = [metricas(y[ix], pred[ix])["mcc"] for ix in orden_boot[:, :k]]
        filas[f"{phi:.2f}"] = dict(k=k, cobertura=k / y.size, **metricas(y[idx], pred[idx]),
                                  ic95_mcc=np.percentile(mcc, [2.5, 97.5]).tolist())
    return dict(coberturas=filas, aurc=float(error.mean()),
                curva=dict(cobertura=(coberturas / y.size).tolist(), riesgo=error.tolist()))


def exploratorio(pv, yv, pt, yt):
    u = float(pv[yv == 1].min())
    filas = {}
    for nombre, p, y in (("validacion", pv, yv), ("test", pt, yt)):
        pred = p >= u
        claros = np.abs(logit(p) - logit(u)) > BANDA
        filas[nombre] = dict(metricas(y[claros], pred[claros]), total=int(y.size),
                             dudosos_isup5=int(np.count_nonzero(~claros & (y == 1))),
                             sensibilidad_sin_rechazo=metricas(y, pred)["sens"])
    return dict(umbral=u, **filas)


def calcular(datos, svm=None, umbral_svm=None):
    umbrales = json.loads((datos / "umbrales_v3.json").read_text(encoding="utf-8"))
    casos = {n: agregar(datos / "probs_v3_seis_modelos.npz", n + "__", permitir_pickle=True)
             for n in umbrales}
    if svm is not None:
        casos[AJUSTADA] = agregar(svm, AJUSTADA + "__")
        umbrales[AJUSTADA] = umbral_svm
    ids_ref, _, y_ref = next(iter(casos.values()))
    if ids_ref.size != 76:
        raise ValueError("Se esperaban 76 casos de TEST.")
    muestras = muestras_estratificadas(y_ref)
    p4 = {}
    for nombre, (ids, p, y) in casos.items():
        if not np.array_equal(ids, ids_ref) or not np.array_equal(y, y_ref):
            raise ValueError(f"Los casos de TEST difieren para {nombre}.")
        p4[nombre] = cobertura(p, y, umbrales[nombre], muestras)

    p2 = {}
    particiones = json.loads((datos / "split_validacion.json").read_text(encoding="utf-8"))["particiones"]
    for red in REDES:
        archivo = datos / f"probs_{red}.npz"
        iv, pv, yv = agregar(archivo, "val_")
        it, pt, yt = agregar(archivo, "test_")
        if iv.size != 24 or set(iv) != set(particiones["validacion"]) or np.intersect1d(iv, it).size:
            raise ValueError(f"Partición de validación inválida para {red}.")
        if not np.array_equal(it, ids_ref) or not np.array_equal(yt, y_ref):
            raise ValueError(f"La partición de TEST difiere para {red}.")
        p2[red] = exploratorio(pv, yv, pt, yt)
    return dict(B=B, semilla=SEMILLA, p4=p4, p2=p2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", required=True, type=Path)
    parser.add_argument("--kaggle", type=Path)
    parser.add_argument("--salida", required=True, type=Path)
    args = parser.parse_args()
    if args.kaggle:
        svm = json.loads((args.kaggle / "svm_kaggle.json").read_text(encoding="utf-8"))
        resultados = calcular(args.datos, args.kaggle / "probs_svm_ajustada.npz", svm["ajustada"]["umbral"])
    else:
        resultados = calcular(args.datos)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(resultados, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")
