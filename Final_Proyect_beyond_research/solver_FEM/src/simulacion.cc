#include "simulacion.h"

#include <deal.II/base/function.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/numerics/solution_transfer.h>
#include <deal.II/numerics/vector_tools.h>

#include <algorithm>
#include <iostream>

template <int dim>
Simulacion<dim>::Simulacion(const Parametros &p)
  : prm(p)
  , solver_(p)
  , salida_(p)
{
  // 1) Las piezas se buscan por nombre en el registro
  problema_ = RegistroProblema<dim>::instancia().crear(p.problema, p);

  // 2) La malla la construye el problema (geometría + boundary_id)
  problema_->crear_malla(triangulation, p.refinamientos_iniciales);

  // 3) Método espacial e integrador
  discretizacion_ = RegistroDiscretizacion<dim>::instancia().crear(p.metodo,
                                                                   p,
                                                                   *problema_,
                                                                   triangulation);
  integrador_ = RegistroIntegrador<dim>::instancia().crear(p.integrador, p);

  // 4) Refinamiento: el nivel actual de la malla es el nivel mínimo
  refinamiento_ =
    std::make_unique<Refinamiento<dim>>(p, triangulation.n_levels() - 1);
}


template <int dim>
void Simulacion<dim>::preparar_sistema()
{
  discretizacion_->preparar_sistema();
  solucion_.reinit(discretizacion_->n_dofs());
}


template <int dim>
void Simulacion<dim>::inicializar_solver(const SparseMatrix<double> &S)
{
  solver_.inicializar(S,
                      discretizacion_->precondicionador_sugerido(),
                      discretizacion_->tamano_bloque());
}


template <int dim>
unsigned int Simulacion<dim>::resolver(const Vector<double> &r)
{
  const unsigned int iteraciones = solver_.resolver(r, solucion_);
  discretizacion_->postproceso(solucion_);
  return iteraciones;
}


template <int dim>
void Simulacion<dim>::refinar_malla()
{
  refinamiento_->refinar(triangulation, *discretizacion_, solucion_);
}


template <int dim>
void Simulacion<dim>::refinar_y_transferir()
{
  // 1) Marcar celdas según la solución actual
  refinamiento_->marcar(triangulation, *discretizacion_, solucion_);

  // 2) Empacar la solución vieja ANTES de cambiar la malla
  //    (prepare_coarsening_and_refinement ajusta las banderas definitivas)
  triangulation.prepare_coarsening_and_refinement();
  SolutionTransfer<dim, Vector<double>> transferencia(
    discretizacion_->dof_handler());
  const Vector<double> anterior = solucion_;
  transferencia.prepare_for_coarsening_and_refinement(anterior);

  // 3) Cambiar la malla y repartir los DoFs nuevos
  triangulation.execute_coarsening_and_refinement();
  preparar_sistema();

  // 4) Interpolar a la malla nueva (la interfaz cambió en deal.II 9.6)
#if DEAL_II_VERSION_GTE(9, 6, 0)
  transferencia.interpolate(solucion_);
#else
  transferencia.interpolate(anterior, solucion_);
#endif

  // 5) Nodos colgantes nuevos + valores de Dirichlet
  discretizacion_->postproceso(solucion_);
}


template <int dim>
void Simulacion<dim>::interpolar_condicion_inicial()
{
  const ScalarFunctionFromFunctionObject<dim> phi0(
    [this](const Point<dim> &x) { return problema_->condicion_inicial(x); });

  VectorTools::interpolate(discretizacion_->mapping(),
                           discretizacion_->dof_handler(),
                           phi0,
                           solucion_);
  discretizacion_->postproceso(solucion_);
}


template <int dim>
double Simulacion<dim>::h_minimo() const
{
  return GridTools::minimal_cell_diameter(triangulation);
}


template <int dim>
double Simulacion<dim>::velocidad_maxima() const
{
  // |u| en los vértices de la malla (igual que tu adveccion_dg_transitorio)
  double u_max = 0.0;
  for (const auto &celda : triangulation.active_cell_iterators())
    for (const unsigned int v : celda->vertex_indices())
      u_max = std::max(u_max, problema_->velocidad(celda->vertex(v)).norm());
  return u_max;
}


template <int dim>
void Simulacion<dim>::escribir_salida(const unsigned int indice,
                                      const double       tiempo)
{
  salida_.escribir(*discretizacion_, solucion_, indice, tiempo);
}


template <int dim>
void Simulacion<dim>::run()
{
  std::cout << "Problema:    " << problema_->nombre() << " (" << dim << "D)\n"
            << "Metodo:      " << prm.metodo << ", grado " << prm.grado << '\n'
            << "Integrador:  " << prm.integrador << '\n'
            << "Hilos:       " << MultithreadInfo::n_threads() << '\n'
            << std::endl;

  integrador_->ejecutar(*this);

  std::cout << "\nResultados en: " << prm.carpeta_salida << "/"
            << prm.prefijo_salida << ".pvd" << std::endl;
}

template class Simulacion<2>;
template class Simulacion<3>;
