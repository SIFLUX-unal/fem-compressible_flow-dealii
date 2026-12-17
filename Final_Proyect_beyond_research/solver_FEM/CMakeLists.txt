##
#  CMake de solver_FEM (varios archivos fuente)
##
cmake_minimum_required(VERSION 3.13.4)

set(TARGET "solver_fem")

# Cada metodo / problema / integrador nuevo = un .cc nuevo en esta lista
set(TARGET_SRC
  src/main.cc
  src/parametros.cc
  src/simulacion.cc
  src/refinamiento.cc
  src/salida.cc
  src/solver_lineal.cc
  src/placa_L.cc
  src/galerkin.cc
  src/dg.cc
  src/estacionario.cc
  src/theta.cc
  src/rk.cc
  )

find_package(deal.II 9.5.0
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} ../ ../../ $ENV{DEAL_II_DIR}
  )
if(NOT ${deal.II_FOUND})
  message(FATAL_ERROR "\n"
    "*** No se encontro deal.II. Pasa -DDEAL_II_DIR=/ruta/a/deal.II ***\n"
    "o define la variable de entorno DEAL_II_DIR.\n"
    )
endif()

deal_ii_initialize_cached_variables()
project(${TARGET})
deal_ii_invoke_autopilot()
