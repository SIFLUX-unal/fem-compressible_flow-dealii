// ---------------------------------------------------------------------
//  Refinamiento: adaptación de malla (AMR), independiente del método.
//
//  Indicador de error por celda: |grad phi|_K * h_K^(1 + dim/2)
//  (el mismo que usa tu GradientEstimation del Step 9), calculado con
//  DerivativeApproximation de deal.II, que funciona tanto con FE_Q como
//  con FE_DGQ.
//
//  Dos pasos separados, porque en el caso transitorio la solución se
//  debe "empacar" (SolutionTransfer) ENTRE marcar y ejecutar:
//     marcar()   -> pone banderas de refinar / engrosar
//     (Simulacion empaca la solución)
//     malla.execute_coarsening_and_refinement()
// ---------------------------------------------------------------------
#pragma once

#include "discretizacion.h"
#include "parametros.h"

#include <deal.II/grid/tria.h>
#include <deal.II/lac/vector.h>

using namespace dealii;

template <int dim>
class Refinamiento
{
public:
  // nivel_minimo: nivel de la malla inicial (no se engruesa por debajo)
  Refinamiento(const Parametros &p, const unsigned int nivel_minimo)
    : fraccion_refinar(p.fraccion_refinar)
    , fraccion_coarsen(p.fraccion_coarsen)
    , nivel_min(nivel_minimo)
    , nivel_max(nivel_minimo + p.niveles_extra_max)
  {}

  // Calcula el indicador y marca las celdas (no cambia la malla todavía)
  void marcar(Triangulation<dim>        &malla,
              const Discretizacion<dim> &disc,
              const Vector<double>      &solucion) const;

  // marcar + ejecutar (caso estacionario: no hay nada que transferir)
  void refinar(Triangulation<dim>        &malla,
               const Discretizacion<dim> &disc,
               const Vector<double>      &solucion) const;

private:
  const double       fraccion_refinar;
  const double       fraccion_coarsen;
  const unsigned int nivel_min;
  const unsigned int nivel_max;
};
