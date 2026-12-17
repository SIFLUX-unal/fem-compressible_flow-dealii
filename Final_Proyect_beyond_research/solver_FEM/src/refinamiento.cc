#include "refinamiento.h"

#include <deal.II/grid/grid_refinement.h>
#include <deal.II/numerics/derivative_approximation.h>

#include <cmath>

template <int dim>
void Refinamiento<dim>::marcar(Triangulation<dim>        &malla,
                               const Discretizacion<dim> &disc,
                               const Vector<double>      &solucion) const
{
  // 1) Indicador de error por celda
  Vector<float> error(malla.n_active_cells());
  DerivativeApproximation::approximate_gradient(disc.mapping(),
                                                disc.dof_handler(),
                                                solucion,
                                                error);

  unsigned int i = 0;
  for (const auto &celda : malla.active_cell_iterators())
    error(i++) *= std::pow(celda->diameter(), 1.0 + 1.0 * dim / 2);

  // 2) Marcar: se refina el 20 % con más error y se engrosa el 10 % con menos
  GridRefinement::refine_and_coarsen_fixed_number(malla,
                                                  error,
                                                  fraccion_refinar,
                                                  fraccion_coarsen);

  // 3) Límites de nivel, para que la malla no crezca sin control
  if (malla.n_levels() > nivel_max)
    for (const auto &celda : malla.active_cell_iterators_on_level(nivel_max))
      celda->clear_refine_flag();
  for (const auto &celda : malla.active_cell_iterators_on_level(nivel_min))
    celda->clear_coarsen_flag();
}


template <int dim>
void Refinamiento<dim>::refinar(Triangulation<dim>        &malla,
                                const Discretizacion<dim> &disc,
                                const Vector<double>      &solucion) const
{
  marcar(malla, disc, solucion);
  malla.execute_coarsening_and_refinement();
}

template class Refinamiento<2>;
template class Refinamiento<3>;
