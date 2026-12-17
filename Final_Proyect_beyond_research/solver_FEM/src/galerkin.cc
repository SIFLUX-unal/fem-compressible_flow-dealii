// ---------------------------------------------------------------------
//  Familia Galerkin con elementos continuos FE_Q:
//    "galerkin" : Galerkin estándar
//    "supg"     : Galerkin + estabilización SUPG
//
//  Ecuación:   -eps lap(phi) + u . grad(phi) + c phi = f
//  Residuo:     R(phi) = -eps lap(phi) + u . grad(phi) + c phi - f
//
//  ---- Galerkin (función de peso w) ----
//    int  eps grad(w).grad(phi) + w (u.grad phi) + c w phi  dx  =  int w f dx
//
//  ---- SUPG: se suma el residuo ponderado con  tau (u . grad w) ----
//    ... + sum_K int_K  tau (u.grad w) [ -eps lap(phi) + u.grad(phi) + c phi ] dx
//        = ... + sum_K int_K tau (u.grad w) f dx
//
//  Es decir, SUPG es Galerkin con la función de peso modificada
//       w  ->  w + tau (u . grad w)        (solo en los términos del residuo)
//  por eso vive en la misma clase: es un indicador, no un método aparte.
//
//  tau tiene unidades de TIEMPO (porque multiplica a u . grad w):
//    optimo : tau = alpha h / (2|u|),  alpha = coth(Pe) - 1/Pe,  Pe = |u| h / (2 eps)
//             (tu Ejercicio 3 usaba tau_long = alpha h / 2 con u_unit; es lo mismo,
//              ya que tau_long * u_unit = (alpha h/(2|u|)) * u )
//    raiz   : tau = 1 / sqrt( (2/dt)^2 + (2|u|/h)^2 + (4 eps/h^2)^2 )
//             (tu L_plate; el término 2/dt solo entra cuando haya integrador
//              temporal, en estacionario dt no existe)
// ---------------------------------------------------------------------
#include "discretizacion.h"

#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/meshworker/mesh_loop.h>
#include <deal.II/meshworker/scratch_data.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <iostream>

enum class Estabilizacion
{
  ninguna,
  supg
};

template <int dim>
class Galerkin : public Discretizacion<dim>
{
public:
  Galerkin(const Parametros    &p,
           const Problema<dim> &problema,
           Triangulation<dim>  &malla,
           const Estabilizacion estab = Estabilizacion::ninguna)
    : Discretizacion<dim>(malla, std::make_unique<FE_Q<dim>>(p.grado))
    , problema(problema)
    , estabilizacion(estab)
    , tipo_tau(p.tau_supg)
    , factor_tau(p.factor_tau)
  {
    if (estabilizacion == Estabilizacion::supg)
      std::cout << "SUPG:        tau " << tipo_tau << ", factor " << factor_tau
                << std::endl;
  }

  void preparar_sistema() override;
  void ensamblar() override;

  std::string precondicionador_sugerido() const override
  {
    return "ilu";
  }

  // tau "raiz" incluye 2/dt cuando el problema es transitorio
  void fijar_paso_tiempo(const double paso) override
  {
    dt = paso;
  }

private:
  // Parámetro de estabilización en un punto de cuadratura
  double tau(double u_mag, double h, double eps) const;

  const Problema<dim> &problema;
  const Estabilizacion estabilizacion;
  const std::string    tipo_tau;
  const double         factor_tau;
  double               dt = 0.0; // 0 = estacionario (se usará con el integrador temporal)

  using Discretizacion<dim>::fe_;
  using Discretizacion<dim>::dofs_;
  using Discretizacion<dim>::mapping_;
  using Discretizacion<dim>::restricciones_;
  using Discretizacion<dim>::patron_;
  using Discretizacion<dim>::A_;
  using Discretizacion<dim>::M_;
  using Discretizacion<dim>::b_;
};


// SUPG es simplemente Galerkin con la estabilización activada.
// Existe como clase aparte solo para poder registrarla con su propio nombre.
template <int dim>
class SUPG : public Galerkin<dim>
{
public:
  SUPG(const Parametros &p, const Problema<dim> &problema, Triangulation<dim> &malla)
    : Galerkin<dim>(p, problema, malla, Estabilizacion::supg)
  {}
};


template <int dim>
double Galerkin<dim>::tau(const double u_mag, const double h, const double eps) const
{
  if (u_mag < 1e-12)
    return 0.0; // sin convección no hay nada que estabilizar

  double t = 0.0;

  if (tipo_tau == "optimo")
    {
      double alpha = 1.0; // límite eps -> 0  (Pe -> infinito)
      if (eps > 0.0)
        {
          const double pe = u_mag * h / (2.0 * eps);
          // coth(Pe) - 1/Pe pierde precisión para Pe pequeño: se usa su serie Pe/3
          alpha = (pe < 1e-3) ? pe / 3.0 : 1.0 / std::tanh(pe) - 1.0 / pe;
        }
      t = alpha * h / (2.0 * u_mag);
    }
  else // "raiz"
    {
      const double term_t = (dt > 0.0) ? 2.0 / dt : 0.0;
      const double term_a = 2.0 * u_mag / h;
      const double term_d = 4.0 * eps / (h * h);
      t = 1.0 / std::sqrt(term_t * term_t + term_a * term_a + term_d * term_d);
    }

  return factor_tau * t;
}


template <int dim>
void Galerkin<dim>::preparar_sistema()
{
  dofs_.distribute_dofs(*fe_);

  // Restricciones: nodos colgantes + Dirichlet fuerte
  restricciones_.clear();
  DoFTools::make_hanging_node_constraints(dofs_, restricciones_);
  for (const auto &[id, cc] : problema.contornos())
    if (cc.tipo == TipoContorno::dirichlet)
      VectorTools::interpolate_boundary_values(
        mapping_, dofs_, id, Functions::ConstantFunction<dim>(cc.valor), restricciones_);
  restricciones_.close();

  DynamicSparsityPattern dsp(dofs_.n_dofs());
  DoFTools::make_sparsity_pattern(dofs_, dsp, restricciones_, /*keep_constrained_dofs=*/false);
  patron_.copy_from(dsp);

  A_.reinit(patron_);
  M_.reinit(patron_);
  b_.reinit(dofs_.n_dofs());
}


namespace
{
  // Lo que cada celda "entrega" al ensamble global
  struct DatosCopia
  {
    FullMatrix<double>                   A_local;
    FullMatrix<double>                   M_local;
    Vector<double>                       b_local;
    std::vector<types::global_dof_index> indices;
  };
} // namespace


template <int dim>
void Galerkin<dim>::ensamblar()
{
  using Iterador = typename DoFHandler<dim>::active_cell_iterator;

  A_ = 0;
  M_ = 0;
  b_ = 0;

  const double eps     = problema.difusion();
  const double c       = problema.reaccion();
  const bool   es_supg = (estabilizacion == Estabilizacion::supg);

  // Trabajo por celda: se ejecuta en paralelo, una tarea por celda
  const auto trabajo_celda = [&](const Iterador               &celda,
                                 MeshWorker::ScratchData<dim> &scratch,
                                 DatosCopia                   &copia) {
    const FEValues<dim> &fe_v = scratch.reinit(celda);
    const unsigned int   n    = fe_v.get_fe().n_dofs_per_cell();
    const double         h    = celda->diameter();

    copia.A_local.reinit(n, n);
    copia.M_local.reinit(n, n);
    copia.b_local.reinit(n);
    copia.indices.resize(n);
    celda->get_dof_indices(copia.indices);

    for (unsigned int q = 0; q < fe_v.n_quadrature_points; ++q)
      {
        const Point<dim>     x   = fe_v.quadrature_point(q);
        const Tensor<1, dim> u   = problema.velocidad(x);
        const double         f   = problema.fuente(x);
        const double         JxW = fe_v.JxW(q);

        const double t = es_supg ? tau(u.norm(), h, eps) : 0.0;

        for (unsigned int i = 0; i < n; ++i)
          {
            const double         w      = fe_v.shape_value(i, q);
            const Tensor<1, dim> grad_w = fe_v.shape_grad(i, q);

            // Parte SUPG de la función de peso:  tau (u . grad w)
            const double w_supg = t * (u * grad_w);

            copia.b_local(i) += (w + w_supg) * f * JxW;

            for (unsigned int j = 0; j < n; ++j)
              {
                const double         phi      = fe_v.shape_value(j, q);
                const Tensor<1, dim> grad_phi = fe_v.shape_grad(j, q);

                // Galerkin
                double a = eps * (grad_w * grad_phi) // difusión
                           + w * (u * grad_phi)      // convección
                           + c * w * phi;            // reacción

                // SUPG: tau (u.grad w) * [ -eps lap(phi) + u.grad(phi) + c phi ]
                if (es_supg)
                  {
                    const double lap_phi = trace(fe_v.shape_hessian(j, q));
                    a += w_supg * (-eps * lap_phi + u * grad_phi + c * phi);
                  }

                copia.A_local(i, j) += a * JxW;

                // Masa: el término dphi/dt del residuo también se pondera
                // con w + tau (u.grad w)  (en Galerkin w_supg = 0)
                copia.M_local(i, j) += (w + w_supg) * phi * JxW;
              }
          }
      }
  };

  // Copia a las matrices globales: se ejecuta en serie (sin condiciones de carrera)
  const auto copiar = [&](const DatosCopia &copia) {
    restricciones_.distribute_local_to_global(
      copia.A_local, copia.b_local, copia.indices, A_, b_);
    // M sin lado derecho: los valores de Dirichlet no cambian en el tiempo,
    // así que su aporte a M (phi^{n+1} - phi^n) es cero
    restricciones_.distribute_local_to_global(copia.M_local, copia.indices, M_);
  };

  const QGauss<dim> cuadratura(fe_->degree + 1);
  UpdateFlags       flags = update_values | update_gradients |
                            update_quadrature_points | update_JxW_values;
  if (es_supg)
    flags |= update_hessians; // SUPG necesita lap(phi) dentro de cada celda

  MeshWorker::ScratchData<dim> scratch(mapping_, *fe_, cuadratura, flags);
  DatosCopia                   copia;

  MeshWorker::mesh_loop(dofs_.begin_active(),
                        dofs_.end(),
                        trabajo_celda,
                        copiar,
                        scratch,
                        copia,
                        MeshWorker::assemble_own_cells);
}


namespace
{
  const Registrador<RegistroDiscretizacion<2>, Galerkin<2>> galerkin_2d("galerkin");
  const Registrador<RegistroDiscretizacion<3>, Galerkin<3>> galerkin_3d("galerkin");
  const Registrador<RegistroDiscretizacion<2>, SUPG<2>>     supg_2d("supg");
  const Registrador<RegistroDiscretizacion<3>, SUPG<3>>     supg_3d("supg");
} // namespace
