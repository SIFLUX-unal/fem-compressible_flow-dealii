// ---------------------------------------------------------------------
//  "dg": Galerkin discontinuo (FE_DGQ) con flujo upwind — convección pura
//
//  Ecuación:   u . grad(phi) + c phi = f
//  (la difusión eps NO entra: requeriría SIPG, que no está en el plan del curso;
//   si el problema trae eps > 0 se avisa por pantalla y se omite)
//
//  Forma débil, celda por celda (se integra por partes la convección en
//  cada K, porque phi es discontinua entre celdas):
//
//    sum_K [ - int_K (u.grad w) phi dx  +  int_K c w phi dx ]
//  + sum_F  int_F [[w]] (u.n) phi_upwind ds            (caras interiores)
//  + sum_{salida}  int_F w (u.n) phi ds                 (frontera, u.n > 0)
//  =  sum_K int_K w f dx
//  -  sum_{entrada} int_F w (u.n) g ds                  (frontera, u.n < 0)
//
//    [[w]]      = salto de w a través de la cara  (w_K - w_vecina)
//    phi_upwind = valor de phi en la celda de donde VIENE el flujo
//
//  Condiciones de contorno: se imponen DÉBILMENTE en la entrada (u.n < 0)
//  a través del dato g. No hay AffineConstraints (ni nodos colgantes:
//  en DG las caras con refinamiento distinto se tratan como subcaras).
//
//  Es tu código L_plate_convec (AdveccionDG) metido en la interfaz común.
// ---------------------------------------------------------------------
#include "discretizacion.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition_block.h>
#include <deal.II/meshworker/mesh_loop.h>
#include <deal.II/meshworker/scratch_data.h>

#include <iostream>

template <int dim>
class DGUpwind : public Discretizacion<dim>
{
public:
  DGUpwind(const Parametros    &p,
           const Problema<dim> &problema,
           Triangulation<dim>  &malla)
    : Discretizacion<dim>(malla, std::make_unique<FE_DGQ<dim>>(p.grado))
    , problema(problema)
  {
    if (problema.difusion() > 0.0)
      std::cout << "AVISO:       DG upwind es solo convectivo; se omite la "
                   "difusion eps = "
                << problema.difusion() << std::endl;
  }

  void preparar_sistema() override;
  void ensamblar() override;

  // Las matrices DG tienen bloques densos por celda: SSOR por bloques
  // (un bloque = los DoFs de una celda) es el precondicionador natural.
  std::string precondicionador_sugerido() const override
  {
    return "ssor_bloque";
  }

  unsigned int tamano_bloque() const override
  {
    return fe_->n_dofs_per_cell();
  }

  // En DG las funciones base de celdas distintas no se solapan: M es
  // diagonal por bloques (un bloque por celda) y su inversa es exacta y barata.
  bool admite_explicito() const override
  {
    return true;
  }

  void aplicar_masa_inversa(const Vector<double> &r,
                            Vector<double>       &x) const override
  {
    masa_inversa.vmult(x, r);
  }

private:
  // Valor de entrada g en un punto de una cara de frontera con id dado.
  // Devuelve false si esa frontera no es Dirichlet (no impone entrada).
  bool dato_entrada(types::boundary_id id, double &g) const;

  const Problema<dim>                                    &problema;
  std::map<types::boundary_id, CondicionContorno>         contornos;

  // Block Jacobi sobre M con un bloque por celda = M^{-1} exacta
  PreconditionBlockJacobi<SparseMatrix<double>> masa_inversa;

  using Discretizacion<dim>::fe_;
  using Discretizacion<dim>::dofs_;
  using Discretizacion<dim>::mapping_;
  using Discretizacion<dim>::restricciones_;
  using Discretizacion<dim>::patron_;
  using Discretizacion<dim>::A_;
  using Discretizacion<dim>::M_;
  using Discretizacion<dim>::b_;
};


template <int dim>
bool DGUpwind<dim>::dato_entrada(const types::boundary_id id, double &g) const
{
  const auto it = contornos.find(id);
  if (it == contornos.end() || it->second.tipo != TipoContorno::dirichlet)
    return false;
  g = it->second.valor;
  return true;
}


template <int dim>
void DGUpwind<dim>::preparar_sistema()
{
  dofs_.distribute_dofs(*fe_);
  contornos = problema.contornos();

  // En DG no hay restricciones: se deja el objeto vacío (y cerrado) para que
  // el postproceso común (distribute) no haga nada.
  restricciones_.clear();
  restricciones_.close();

  // Patrón "de flujo": acopla cada celda con sus vecinas por las caras
  DynamicSparsityPattern dsp(dofs_.n_dofs());
  DoFTools::make_flux_sparsity_pattern(dofs_, dsp);
  patron_.copy_from(dsp);

  A_.reinit(patron_);
  M_.reinit(patron_);
  b_.reinit(dofs_.n_dofs());
}


namespace
{
  // Aporte de una cara interior: acopla los DoFs de las DOS celdas vecinas
  struct DatosCopiaCara
  {
    FullMatrix<double>                   A_cara;
    std::vector<types::global_dof_index> indices_conjuntos;
  };

  struct DatosCopiaDG
  {
    FullMatrix<double>                   A_local;
    FullMatrix<double>                   M_local;
    Vector<double>                       b_local;
    std::vector<types::global_dof_index> indices;
    std::vector<DatosCopiaCara>          caras;
  };
} // namespace


template <int dim>
void DGUpwind<dim>::ensamblar()
{
  using Iterador = typename DoFHandler<dim>::active_cell_iterator;

  A_ = 0;
  M_ = 0;
  b_ = 0;

  const double c = problema.reaccion();

  // ---- 1) Celda:  - (u.grad w) phi + c w phi ,   rhs: w f -----------------
  const auto trabajo_celda = [&](const Iterador               &celda,
                                 MeshWorker::ScratchData<dim> &scratch,
                                 DatosCopiaDG                 &copia) {
    const FEValues<dim> &fe_v = scratch.reinit(celda);
    const unsigned int   n    = fe_v.get_fe().n_dofs_per_cell();

    copia.A_local.reinit(n, n);
    copia.M_local.reinit(n, n);
    copia.b_local.reinit(n);
    copia.indices.resize(n);
    copia.caras.clear(); // el objeto de copia se reutiliza entre celdas
    celda->get_dof_indices(copia.indices);

    for (unsigned int q = 0; q < fe_v.n_quadrature_points; ++q)
      {
        const Point<dim>     x   = fe_v.quadrature_point(q);
        const Tensor<1, dim> u   = problema.velocidad(x);
        const double         f   = problema.fuente(x);
        const double         JxW = fe_v.JxW(q);

        for (unsigned int i = 0; i < n; ++i)
          {
            const double         w      = fe_v.shape_value(i, q);
            const Tensor<1, dim> grad_w = fe_v.shape_grad(i, q);

            copia.b_local(i) += w * f * JxW;

            for (unsigned int j = 0; j < n; ++j)
              {
                const double phi = fe_v.shape_value(j, q);
                copia.A_local(i, j) += (-(u * grad_w) * phi + c * w * phi) * JxW;
                copia.M_local(i, j) += w * phi * JxW;
              }
          }
      }
  };

  // ---- 2) Cara de frontera: salida -> matriz, entrada -> rhs con g ----------
  const auto trabajo_frontera = [&](const Iterador               &celda,
                                    const unsigned int            cara,
                                    MeshWorker::ScratchData<dim> &scratch,
                                    DatosCopiaDG                 &copia) {
    const FEFaceValuesBase<dim> &fe_f = scratch.reinit(celda, cara);
    const unsigned int           n    = fe_f.get_fe().n_dofs_per_cell();
    const types::boundary_id     id   = celda->face(cara)->boundary_id();

    double     g        = 0.0;
    const bool hay_dato = dato_entrada(id, g);

    for (unsigned int q = 0; q < fe_f.n_quadrature_points; ++q)
      {
        const double u_n = problema.velocidad(fe_f.quadrature_point(q)) *
                           fe_f.normal_vector(q);
        const double JxW = fe_f.JxW(q);

        if (u_n > 0 || !hay_dato)
          {
            // Salida (o frontera sin dato): phi se toma del interior
            for (unsigned int i = 0; i < n; ++i)
              for (unsigned int j = 0; j < n; ++j)
                copia.A_local(i, j) +=
                  fe_f.shape_value(i, q) * fe_f.shape_value(j, q) * u_n * JxW;
          }
        else
          {
            // Entrada: phi = g llega desde afuera (condición débil)
            for (unsigned int i = 0; i < n; ++i)
              copia.b_local(i) += -fe_f.shape_value(i, q) * g * u_n * JxW;
          }
      }
  };

  // ---- 3) Cara interior: [[w]] (u.n) phi_upwind ------------------------------
  const auto trabajo_cara = [&](const Iterador               &celda,
                                const unsigned int            f,
                                const unsigned int            sf,
                                const Iterador               &vecina,
                                const unsigned int            nf,
                                const unsigned int            nsf,
                                MeshWorker::ScratchData<dim> &scratch,
                                DatosCopiaDG                 &copia) {
    const FEInterfaceValues<dim> &fe_iv =
      scratch.reinit(celda, f, sf, vecina, nf, nsf);

    copia.caras.emplace_back();
    DatosCopiaCara &cara = copia.caras.back();

    const unsigned int n   = fe_iv.n_current_interface_dofs();
    cara.indices_conjuntos = fe_iv.get_interface_dof_indices();
    cara.A_cara.reinit(n, n);

    const auto &puntos = fe_iv.get_quadrature_points();

    for (unsigned int q = 0; q < fe_iv.n_quadrature_points; ++q)
      {
        // normal: apunta desde 'celda' hacia 'vecina'
        const double u_n = problema.velocidad(puntos[q]) * fe_iv.normal(q);
        const double JxW = fe_iv.JxW(q);

        // upwind: si u.n > 0 el flujo SALE de 'celda' -> se usa phi de 'celda'.
        // OJO: el primer argumento de shape_value es here_or_there:
        //      true = 'celda' (aquí),  false = 'vecina' (allá)
        const bool upwind_es_celda = (u_n > 0);

        for (unsigned int i = 0; i < n; ++i)
          for (unsigned int j = 0; j < n; ++j)
            cara.A_cara(i, j) += fe_iv.jump_in_shape_values(i, q) *
                                 fe_iv.shape_value(upwind_es_celda, j, q) * u_n * JxW;
      }
  };

  // ---- Copia a las matrices globales (serie) --------------------------------
  const auto copiar = [&](const DatosCopiaDG &copia) {
    restricciones_.distribute_local_to_global(
      copia.A_local, copia.b_local, copia.indices, A_, b_);
    restricciones_.distribute_local_to_global(copia.M_local, copia.indices, M_);
    for (const auto &cara : copia.caras)
      restricciones_.distribute_local_to_global(cara.A_cara,
                                                cara.indices_conjuntos,
                                                A_);
  };

  const unsigned int  nq = fe_->degree + 1;
  const QGauss<dim>   cuadratura(nq);
  const QGauss<dim-1> cuadratura_cara(nq);

  const UpdateFlags flags_celda = update_values | update_gradients |
                                  update_quadrature_points | update_JxW_values;
  const UpdateFlags flags_cara = update_values | update_quadrature_points |
                                 update_JxW_values | update_normal_vectors;

  MeshWorker::ScratchData<dim> scratch(
    mapping_, *fe_, cuadratura, flags_celda, cuadratura_cara, flags_cara);
  DatosCopiaDG copia;

  MeshWorker::mesh_loop(dofs_.begin_active(),
                        dofs_.end(),
                        trabajo_celda,
                        copiar,
                        scratch,
                        copia,
                        MeshWorker::assemble_own_cells |
                          MeshWorker::assemble_boundary_faces |
                          MeshWorker::assemble_own_interior_faces_once,
                        trabajo_frontera,
                        trabajo_cara);

  // Invierte cada bloque de M (una vez por malla)
  masa_inversa.initialize(
    M_,
    PreconditionBlockJacobi<SparseMatrix<double>>::AdditionalData(tamano_bloque()));
}


namespace
{
  const Registrador<RegistroDiscretizacion<2>, DGUpwind<2>> dg_2d("dg");
  const Registrador<RegistroDiscretizacion<3>, DGUpwind<3>> dg_3d("dg");
} // namespace
