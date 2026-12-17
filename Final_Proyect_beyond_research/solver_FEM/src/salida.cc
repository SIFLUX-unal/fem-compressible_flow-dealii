#include "salida.h"

#include <deal.II/base/data_out_base.h>
#include <deal.II/base/utilities.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/numerics/data_out.h>

#include <algorithm>
#include <filesystem>
#include <fstream>

template <int dim>
void Salida<dim>::escribir(const Discretizacion<dim> &disc,
                           const Vector<double>      &solucion,
                           const unsigned int         indice,
                           const double               tiempo)
{
  std::filesystem::create_directories(carpeta);

  DataOut<dim> data_out;
  data_out.attach_dof_handler(disc.dof_handler());
  // type_dof_data explícito: con grado 0 (DG) hay un DoF por celda y deal.II
  // no podría distinguirlo de un dato por celda
  data_out.add_data_vector(solucion, "phi", DataOut<dim>::type_dof_data);
  data_out.build_patches(disc.mapping(), std::max(1u, disc.elemento().degree));

  DataOutBase::VtkFlags flags;
  flags.compression_level = DataOutBase::CompressionLevel::best_speed;
  flags.time              = tiempo;
  flags.cycle             = indice;
  data_out.set_flags(flags);

  const std::string nombre =
    prefijo + "-" + Utilities::int_to_string(indice, 4) + ".vtu";
  std::ofstream archivo(carpeta + "/" + nombre);
  data_out.write_vtu(archivo);

  // La malla real (celdas, sin las subdivisiones de visualización de los
  // elementos de grado > 1) en un archivo aparte: <prefijo>_malla-XXXX.vtu.
  // En ParaView se abre junto al .vtu y se muestra como Wireframe.
  std::ofstream malla(carpeta + "/" + prefijo + "_malla-" +
                      Utilities::int_to_string(indice, 4) + ".vtu");
  GridOut().write_vtu(disc.dof_handler().get_triangulation(), malla);

  // El .pvd se reescribe completo cada vez (así sirve aunque la corrida se corte)
  registros.emplace_back(tiempo, nombre);
  std::ofstream pvd(carpeta + "/" + prefijo + ".pvd");
  DataOutBase::write_pvd_record(pvd, registros);
}

template class Salida<2>;
template class Salida<3>;
