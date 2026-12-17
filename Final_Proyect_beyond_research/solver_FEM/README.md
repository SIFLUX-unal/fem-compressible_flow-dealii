# solver_FEM — un "ANSYS chiquito" sobre deal.II

Un solo ejecutable donde el problema, el método espacial y el integrador temporal
se eligen **por nombre** desde un archivo `.prm`.

## Compilar y correr

```bash
cd solver_FEM
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..      # (usa DEAL_II_DIR de tu ~/.bashrc)
make -j
./solver_fem ../parametros.prm
./solver_fem ../ejemplos/supg_theta.prm  # o cualquier ejemplo
```

Los resultados quedan en la carpeta de `Salida > Carpeta` (se crea donde ejecutes):
abre **`solucion.pvd`** en ParaView para recorrer la serie (ciclos o tiempo) con play.
La malla real (sin las subdivisiones de visualización de los elementos de grado > 1)
queda en `solucion_malla-XXXX.vtu`; ábrela junto a la solución y muéstrala como *Wireframe*.
`parametros_usados.prm` guarda todos los valores con los que corrió.

Un `.prm` solo necesita las líneas que cambian; el resto toma su valor por defecto
(mira los archivos de `ejemplos/`).

## Piezas intercambiables

| Pieza | Clase base | Qué decide | Opciones hoy |
|---|---|---|---|
| Problema | `Problema<dim>` | física, geometría, contornos | `placa_L` |
| Método | `Discretizacion<dim>` | elemento, restricciones, ensamble de M, A, b | `galerkin`, `supg`, `dg` |
| Integrador | `Integrador<dim>` | estacionario / avance en el tiempo | `estacionario`, `theta`, `rk` |

Comunes a todos: malla, `SolverLineal`, `Refinamiento` (AMR), `Salida` (VTU + PVD).

### Qué combinaciones funcionan

| | `estacionario` | `theta` | `rk` |
|---|---|---|---|
| `galerkin` | sí | sí | no (M no se invierte barato) |
| `supg` | sí | sí (usa `Tau SUPG = raiz` para incluir 2/dt) | no |
| `dg` | sí | sí | sí (usa `CFL > 0`) |

## Sistema que arma cada método

    M dphi/dt + A phi = b

- `estacionario`: resuelve `A phi = b` en ciclos de refinamiento adaptativo.
- `theta`: `(M + theta dt A) phi^{n+1} = (M - (1-theta) dt A) phi^n + dt b`.
  La matriz y su precondicionador se arman una vez por malla.
- `rk`: `dphi/dt = M^{-1}(b - A phi)` con RK de orden 1, 2, 3 (SSP) o 4.

`dt` puede ser fijo o por CFL (`dt = CFL h_min / ((2p+1)|u|max)`, recalculado tras
cada refinamiento). Con AMR en el tiempo la solución se transfiere a la malla nueva
(`SolutionTransfer`).

## Cómo agregar algo nuevo

1. Crear `src/mi_metodo.cc` con la clase (hereda de `Discretizacion<dim>`).
2. Al final del archivo, registrarla:
   ```cpp
   namespace {
     const Registrador<RegistroDiscretizacion<2>, MiMetodo<2>> r2("mi_metodo");
     const Registrador<RegistroDiscretizacion<3>, MiMetodo<3>> r3("mi_metodo");
   }
   ```
3. Agregar `src/mi_metodo.cc` a `TARGET_SRC` en `CMakeLists.txt`.
4. En el `.prm`: `set Nombre = mi_metodo`. No se edita ningún otro archivo.

Igual para un problema (`Problema<dim>`, `RegistroProblema`) o un integrador
(hereda de `IntegradorTemporal<dim>` e implementa `preparar_esquema` y `paso`).

## Mapa de archivos (`src/`)

- `main.cc` — lee el `.prm`, arma la `Simulacion`.
- `parametros.{h,cc}` — todas las opciones del `.prm`.
- `registro.h` — fábrica con auto-registro (el "selector").
- `problema.h`, `placa_L.cc` — física y geometría.
- `discretizacion.h` — interfaz de los métodos (M, A, b, M⁻¹, dt).
- `galerkin.cc` — Galerkin y SUPG en la misma clase
  (SUPG = Galerkin con peso `w + tau (u·grad w)`, `Tau SUPG = optimo | raiz`).
- `dg.cc` — DG upwind con `FE_DGQ`, solo convectivo (si `eps > 0` avisa y la omite);
  entrada impuesta débilmente; M⁻¹ exacta con Block Jacobi.
- `integrador.h`, `estacionario.cc` — ciclos de refinamiento.
- `integrador_temporal.h`, `theta.cc`, `rk.cc` — bucle en el tiempo y esquemas.
- `simulacion.{h,cc}` — director de orquesta (incluye refinar + transferir).
- `solver_lineal.{h,cc}`, `refinamiento.{h,cc}`, `salida.{h,cc}` — servicios comunes.

## Convenciones a tener en cuenta

- Condición inicial: se impone el contorno desde t = 0 (`phi0 = g` en Dirichlet).
- Vértices compartidos por dos bordes Dirichlet (FE_Q): gana el `boundary_id` menor.
- `u`, `g` y `f` no dependen del tiempo todavía (M, A, b solo cambian con la malla).

## Pruebas

`pruebas/` tiene un `.prm` por ejercicio del semillero, configurado igual que el código
original para comparar número a número (`||phi||_2` en la salida):

| Archivo | Compara con |
|---|---|
| `p1_galerkin_ej2.prm` | Ejercicio 2 (Galerkin estacionario) |
| `p2_supg_ej3.prm` | Ejercicio 3 (SUPG estacionario) |
| `p3_dg_estacionario.prm` | L_plate_convec (DG estacionario) |
| `p4_dg_transitorio.prm` | adveccion_dg_transitorio (DG con RK / theta) |
| `p5_supg_transitorio.prm` | L_plate y deal_26 (SUPG transitorio; requiere 3 cambios al código original) |

Los valores esperados y los pasos están en la guía de pruebas.

## Pendiente

Datos dependientes del tiempo → problemas no lineales. (SIPG / difusión en DG no está en el plan.)
