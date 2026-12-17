<!-- Pegar esta sección al final del README.md del repositorio y luego borrar este archivo -->

## Ejercicios sobre la placa en L

Programas independientes, uno por ejercicio. Cada carpeta se compila con
`cmake . && make` y genera el ejecutable `placa_L_V6`
(`adveccion_dg_transitorio` en `DGFEM_RK_placa_L`).

| Carpeta | Contenido |
|---|---|
| `Ejercicio 2` | Convección–difusión estacionaria con Galerkin y refinamiento adaptativo (basado en Step 6), en 2D y 3D |
| `Ejercicio 3` | Convección–difusión estacionaria estabilizada con SUPG (basado en Step 9) |
| `L_plate` | Convección–difusión transitoria con SUPG, esquema theta y refinamiento adaptativo (Step 26) |
| `L_plate_verificacion` | Copia de `L_plate` con los ajustes de condiciones de contorno usados en la verificación del informe |
| `L_plate_convec` | Convección pura estacionaria con Galerkin discontinuo upwind (basado en Step 12) |
| `DGFEM_theta_placa_L` | Convección transitoria con Galerkin discontinuo y esquema theta |
| `DGFEM_RK_placa_L` | Convección transitoria con Galerkin discontinuo, esquema theta o Runge–Kutta explícito |

## Solver modular (`solver_FEM`)

Código conjunto que reúne los ejercicios anteriores. El problema, el método
espacial (Galerkin, SUPG o DG upwind) y el integrador temporal (estacionario,
theta o Runge–Kutta) se eligen en un archivo de parámetros `.prm`, sin
recompilar. Las instrucciones de compilación y uso están en
[`solver_FEM/README.md`](solver_FEM/README.md).

```bash
cd solver_FEM && mkdir build && cd build
cmake -DDEAL_II_DIR=/ruta/a/deal.II ..
make -j4
./solver_fem ../pruebas/p2_supg_ej3.prm
```

## Informe final

La carpeta `Informe final` contiene el informe en PDF, su fuente LaTeX, las
figuras y los scripts de ParaView y Python que las generan
(ver `Informe final/scripts/LEEME.md`).

Probado con deal.II 9.5.1 y 9.7.1.
