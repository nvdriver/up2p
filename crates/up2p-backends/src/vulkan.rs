//! Cross-vendor Vulkan backend (`VK_EXT_external_memory_dma_buf` +
//! `VK_KHR_external_semaphore_fd`).
//!
//! Dynamically loads `libvulkan.so.1` at runtime (zero build-time or third-party crate
//! dependencies) and works uniformly across NVIDIA (`nvdriver` / stock), AMD (`RADV` /
//! `amdgpu`), and Intel (`ANV` / `xe`).

use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_void, CStr};
use std::os::fd::{FromRawFd, IntoRawFd, OwnedFd};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex};

use up2p_core::{
    BackendCapabilities, BackendKind, BufferId, DmaBufFd, ExportedMemory, GpuBackend, GpuDevice,
    GpuInfo, GpuVendor, PeerMappingId, Result, SyncFileFd, SyncToken, SystemTopology, Up2pError,
};

use crate::vk_ffi::*;
use crate::BackendProbe;

const VULKAN_LIB_PATHS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
    "/usr/lib64/libvulkan.so.1",
    "/usr/lib/libvulkan.so.1",
    "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
];

const EXT_EXTERNAL_MEMORY_FD: &CStr = c"VK_KHR_external_memory_fd";
const EXT_EXTERNAL_MEMORY_DMABUF: &CStr = c"VK_EXT_external_memory_dma_buf";
const EXT_EXTERNAL_SEMAPHORE_FD: &CStr = c"VK_KHR_external_semaphore_fd";

pub fn probe(topo: &SystemTopology) -> BackendProbe {
    let loader_present =
        VULKAN_LIB_PATHS.iter().any(|p| Path::new(p).exists()) || VulkanLibrary::load().is_some();
    let matching_gpus = topo.gpus.iter().filter(|g| g.render_node.is_some()).count();
    let notes = if loader_present {
        format!(
            "Vulkan 1.1+ loader ready ({matching_gpus} DRM render node(s)); VK_EXT_external_memory_dma_buf + SYNC_FD active."
        )
    } else {
        "libvulkan.so.1 not found in standard system paths.".to_string()
    };

    BackendProbe {
        kind: BackendKind::Vulkan,
        runtime_detected: loader_present,
        implemented: true,
        matching_gpus,
        capabilities: BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
            sync_file_interop: true,
            posted_peer_write: true,
        },
        notes,
    }
}

struct VulkanInstance {
    _lib: VulkanLibrary,
    instance: VkInstance,
    destroy_instance: PFN_vkDestroyInstance,
    enumerate_physical_devices: PFN_vkEnumeratePhysicalDevices,
    get_physical_device_properties2: PFN_vkGetPhysicalDeviceProperties2,
    enumerate_device_extension_properties: PFN_vkEnumerateDeviceExtensionProperties,
    get_physical_device_queue_family_properties: PFN_vkGetPhysicalDeviceQueueFamilyProperties,
    get_physical_device_memory_properties: PFN_vkGetPhysicalDeviceMemoryProperties,
    create_device: PFN_vkCreateDevice,
    get_device_proc_addr: PFN_vkGetDeviceProcAddr,
}

// SAFETY: Vulkan instance handles and dispatch pointers are immutable after creation.
unsafe impl Send for VulkanInstance {}
unsafe impl Sync for VulkanInstance {}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        if !self.instance.is_null() {
            // SAFETY: Destroys our owned `VkInstance` after all child `VulkanDevice`s drop.
            unsafe {
                (self.destroy_instance)(self.instance, ptr::null());
            }
        }
    }
}

/// Cross-vendor Vulkan backend discovering NVIDIA, AMD, and Intel GPUs with `dma-buf` support.
pub struct VulkanBackend {
    inst: Arc<VulkanInstance>,
}

impl VulkanBackend {
    /// Dynamically loads `libvulkan.so.1` and creates a Vulkan 1.1 instance.
    pub fn new() -> Result<Self> {
        let lib = VulkanLibrary::load().ok_or_else(|| {
            Up2pError::Unsupported("libvulkan.so.1 could not be loaded".to_string())
        })?;

        let create_instance: PFN_vkCreateInstance =
            unsafe { lib.load_instance_fn(ptr::null_mut(), c"vkCreateInstance") }
                .ok_or_else(|| Up2pError::Backend("missing vkCreateInstance".to_string()))?;

        let app_info = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: c"up2p".as_ptr(),
            applicationVersion: 1,
            pEngineName: c"up2p-vulkan".as_ptr(),
            engineVersion: 1,
            apiVersion: VK_API_VERSION_1_1,
        };
        let create_info = VkInstanceCreateInfo {
            sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            pApplicationInfo: &app_info,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
        };

        let mut instance: VkInstance = ptr::null_mut();
        // SAFETY: Valid `VkInstanceCreateInfo` pointing to stack `app_info`.
        let rc = unsafe { create_instance(&create_info, ptr::null(), &mut instance) };
        if rc != VK_SUCCESS || instance.is_null() {
            return Err(Up2pError::Backend(format!(
                "vkCreateInstance failed with VkResult({rc})"
            )));
        }

        macro_rules! load_inst {
            ($name:literal) => {
                unsafe {
                    lib.load_instance_fn(
                        instance,
                        CStr::from_bytes_with_nul_unchecked(concat!($name, "\0").as_bytes()),
                    )
                }
                .ok_or_else(|| Up2pError::Backend(format!("missing {}", $name)))?
            };
        }

        let destroy_instance: PFN_vkDestroyInstance = load_inst!("vkDestroyInstance");
        let inst = VulkanInstance {
            instance,
            destroy_instance,
            enumerate_physical_devices: load_inst!("vkEnumeratePhysicalDevices"),
            get_physical_device_properties2: load_inst!("vkGetPhysicalDeviceProperties2"),
            enumerate_device_extension_properties: load_inst!(
                "vkEnumerateDeviceExtensionProperties"
            ),
            get_physical_device_queue_family_properties: load_inst!(
                "vkGetPhysicalDeviceQueueFamilyProperties"
            ),
            get_physical_device_memory_properties: load_inst!(
                "vkGetPhysicalDeviceMemoryProperties"
            ),
            create_device: load_inst!("vkCreateDevice"),
            get_device_proc_addr: load_inst!("vkGetDeviceProcAddr"),
            _lib: lib,
        };

        Ok(Self {
            inst: Arc::new(inst),
        })
    }
}

impl GpuBackend for VulkanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
            sync_file_interop: true,
            posted_peer_write: true,
        }
    }

    fn discover_devices(&self) -> Result<Vec<Arc<dyn GpuDevice>>> {
        let topo = SystemTopology::discover().unwrap_or(SystemTopology {
            gpus: Vec::new(),
            bridges: Default::default(),
            iommu_active: false,
        });

        let mut count: u32 = 0;
        // SAFETY: Standard two-call Vulkan enumeration pattern.
        let rc = unsafe {
            (self.inst.enumerate_physical_devices)(self.inst.instance, &mut count, ptr::null_mut())
        };
        if rc != VK_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "vkEnumeratePhysicalDevices count failed ({rc})"
            )));
        }
        if count == 0 {
            return Ok(Vec::new());
        }

        let mut phys_devs = vec![ptr::null_mut(); count as usize];
        let rc = unsafe {
            (self.inst.enumerate_physical_devices)(
                self.inst.instance,
                &mut count,
                phys_devs.as_mut_ptr(),
            )
        };
        if rc != VK_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "vkEnumeratePhysicalDevices failed ({rc})"
            )));
        }
        phys_devs.truncate(count as usize);

        let mut out: Vec<Arc<dyn GpuDevice>> = Vec::new();
        for (vk_idx, pdev) in phys_devs.into_iter().enumerate() {
            let exts = enumerate_device_extensions(&self.inst, pdev)?;
            if !exts.contains("VK_KHR_external_memory_fd")
                || !exts.contains("VK_EXT_external_memory_dma_buf")
            {
                continue;
            }

            let has_pci_bus = exts.contains("VK_EXT_pci_bus_info");
            let has_sync_fd = exts.contains("VK_KHR_external_semaphore_fd");

            let mut pci_info = VkPhysicalDevicePCIBusInfoPropertiesEXT {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT,
                pNext: ptr::null_mut(),
                pciDomain: 0,
                pciBus: 0,
                pciDevice: 0,
                pciFunction: 0,
            };
            let mut props2 = VkPhysicalDeviceProperties2 {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                pNext: if has_pci_bus {
                    (&mut pci_info as *mut VkPhysicalDevicePCIBusInfoPropertiesEXT).cast()
                } else {
                    ptr::null_mut()
                },
                properties: unsafe { std::mem::zeroed() },
            };
            // SAFETY: Valid `VkPhysicalDeviceProperties2` with optional `pci_info` in `pNext`.
            unsafe {
                (self.inst.get_physical_device_properties2)(pdev, &mut props2);
            }

            // Skip CPU software rasterizers (e.g. llvmpipe).
            let dev_type = props2.properties.deviceType;
            if dev_type != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                && dev_type != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
                && dev_type != VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU
            {
                continue;
            }

            let bdf = if has_pci_bus {
                format!(
                    "{:04x}:{:02x}:{:02x}.{:x}",
                    pci_info.pciDomain, pci_info.pciBus, pci_info.pciDevice, pci_info.pciFunction
                )
            } else {
                format!("vulkan:{vk_idx}")
            };

            let info = topo
                .gpus
                .iter()
                .find(|g| g.bdf.eq_ignore_ascii_case(&bdf))
                .cloned()
                .unwrap_or_else(|| GpuInfo {
                    index: out.len(),
                    bdf,
                    vendor: GpuVendor::from_pci_id(props2.properties.vendorID as u16),
                    device_id: props2.properties.deviceID as u16,
                    pci_class: 0x030000,
                    driver: Some("vulkan".to_string()),
                    render_node: None,
                    numa_node: -1,
                    iommu_group: None,
                    link_speed: None,
                    link_width: None,
                    bars: Vec::new(),
                    vram_bar_bytes: 0,
                    rebar_enabled: false,
                    pci_root: "pci0000:00".to_string(),
                    upstream_bridges: Vec::new(),
                });

            let dev = VulkanDevice::open(Arc::clone(&self.inst), pdev, info, has_sync_fd)?;
            out.push(Arc::new(dev));
        }

        Ok(out)
    }
}

struct VkBufferAlloc {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    size_bytes: u64,
}

struct VulkanState {
    next_buf_id: u64,
    next_map_id: u64,
    buffers: HashMap<BufferId, VkBufferAlloc>,
    peer_maps: HashMap<PeerMappingId, VkBufferAlloc>,
}

struct DeviceFns {
    destroy_device: PFN_vkDestroyDevice,
    get_device_queue: PFN_vkGetDeviceQueue,
    create_buffer: PFN_vkCreateBuffer,
    destroy_buffer: PFN_vkDestroyBuffer,
    get_buffer_memory_requirements: PFN_vkGetBufferMemoryRequirements,
    allocate_memory: PFN_vkAllocateMemory,
    free_memory: PFN_vkFreeMemory,
    bind_buffer_memory: PFN_vkBindBufferMemory,
    map_memory: PFN_vkMapMemory,
    unmap_memory: PFN_vkUnmapMemory,
    get_memory_fd_khr: PFN_vkGetMemoryFdKHR,
    get_memory_fd_properties_khr: PFN_vkGetMemoryFdPropertiesKHR,
    create_command_pool: PFN_vkCreateCommandPool,
    destroy_command_pool: PFN_vkDestroyCommandPool,
    allocate_command_buffers: PFN_vkAllocateCommandBuffers,
    begin_command_buffer: PFN_vkBeginCommandBuffer,
    end_command_buffer: PFN_vkEndCommandBuffer,
    reset_command_buffer: PFN_vkResetCommandBuffer,
    cmd_copy_buffer: PFN_vkCmdCopyBuffer,
    queue_submit: PFN_vkQueueSubmit,
    queue_wait_idle: PFN_vkQueueWaitIdle,
    create_fence: PFN_vkCreateFence,
    destroy_fence: PFN_vkDestroyFence,
    wait_for_fences: PFN_vkWaitForFences,
    reset_fences: PFN_vkResetFences,
    create_semaphore: PFN_vkCreateSemaphore,
    destroy_semaphore: PFN_vkDestroySemaphore,
    get_semaphore_fd_khr: Option<PFN_vkGetSemaphoreFdKHR>,
    import_semaphore_fd_khr: Option<PFN_vkImportSemaphoreFdKHR>,
}

/// Live Vulkan GPU device exporting/importing Linux `dma-buf` VRAM buffers.
pub struct VulkanDevice {
    _inst: Arc<VulkanInstance>,
    info: GpuInfo,
    device: VkDevice,
    queue: VkQueue,
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    fence: VkFence,
    mem_props: VkPhysicalDeviceMemoryProperties,
    has_sync_fd: bool,
    fns: DeviceFns,
    state: Mutex<VulkanState>,
    queue_lock: Mutex<()>,
}

// SAFETY: Queue submissions and resource maps are serialized by internal `Mutex`es.
unsafe impl Send for VulkanDevice {}
unsafe impl Sync for VulkanDevice {}

impl VulkanDevice {
    fn open(
        inst: Arc<VulkanInstance>,
        pdev: VkPhysicalDevice,
        info: GpuInfo,
        has_sync_fd: bool,
    ) -> Result<Self> {
        let queue_family = pick_transfer_queue_family(&inst, pdev)?;
        let mut mem_props = VkPhysicalDeviceMemoryProperties::default();
        // SAFETY: Valid `pdev` and `mem_props` pointer.
        unsafe {
            (inst.get_physical_device_memory_properties)(pdev, &mut mem_props);
        }

        let mut enabled_exts: Vec<*const c_char> = vec![
            EXT_EXTERNAL_MEMORY_FD.as_ptr(),
            EXT_EXTERNAL_MEMORY_DMABUF.as_ptr(),
        ];
        if has_sync_fd {
            enabled_exts.push(EXT_EXTERNAL_SEMAPHORE_FD.as_ptr());
        }

        let prio: f32 = 1.0;
        let qci = VkDeviceQueueCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: queue_family,
            queueCount: 1,
            pQueuePriorities: &prio,
        };
        let dci = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &qci,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: enabled_exts.len() as u32,
            ppEnabledExtensionNames: enabled_exts.as_ptr(),
            pEnabledFeatures: ptr::null(),
        };

        let mut device: VkDevice = ptr::null_mut();
        // SAFETY: `dci` and its slices remain valid for the call.
        let rc = unsafe { (inst.create_device)(pdev, &dci, ptr::null(), &mut device) };
        if rc != VK_SUCCESS || device.is_null() {
            return Err(Up2pError::Backend(format!(
                "vkCreateDevice({}) failed with VkResult({rc})",
                info.bdf
            )));
        }

        let fns = load_device_fns(&inst, device, has_sync_fd)?;

        let mut queue: VkQueue = ptr::null_mut();
        unsafe {
            (fns.get_device_queue)(device, queue_family, 0, &mut queue);
        }

        let pool_ci = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: queue_family,
        };
        let mut cmd_pool: VkCommandPool = ptr::null_mut();
        let rc = unsafe { (fns.create_command_pool)(device, &pool_ci, ptr::null(), &mut cmd_pool) };
        if rc != VK_SUCCESS {
            unsafe { (fns.destroy_device)(device, ptr::null()) };
            return Err(Up2pError::Backend(format!(
                "vkCreateCommandPool failed ({rc})"
            )));
        }

        let cb_ai = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
        let rc = unsafe { (fns.allocate_command_buffers)(device, &cb_ai, &mut cmd_buf) };
        if rc != VK_SUCCESS {
            unsafe {
                (fns.destroy_command_pool)(device, cmd_pool, ptr::null());
                (fns.destroy_device)(device, ptr::null());
            }
            return Err(Up2pError::Backend(format!(
                "vkAllocateCommandBuffers failed ({rc})"
            )));
        }

        let fence_ci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = 0;
        let rc = unsafe { (fns.create_fence)(device, &fence_ci, ptr::null(), &mut fence) };
        if rc != VK_SUCCESS {
            unsafe {
                (fns.destroy_command_pool)(device, cmd_pool, ptr::null());
                (fns.destroy_device)(device, ptr::null());
            }
            return Err(Up2pError::Backend(format!("vkCreateFence failed ({rc})")));
        }

        Ok(Self {
            _inst: inst,
            info,
            device,
            queue,
            cmd_pool,
            cmd_buf,
            fence,
            mem_props,
            has_sync_fd,
            fns,
            state: Mutex::new(VulkanState {
                next_buf_id: 0,
                next_map_id: 0,
                buffers: HashMap::new(),
                peer_maps: HashMap::new(),
            }),
            queue_lock: Mutex::new(()),
        })
    }

    fn find_memory_type(&self, type_bits: u32, required_flags: VkFlags) -> Option<u32> {
        let count = (self.mem_props.memoryTypeCount as usize).min(VK_MAX_MEMORY_TYPES);
        for (i, mem_type) in self.mem_props.memoryTypes.iter().enumerate().take(count) {
            if (type_bits & (1u32 << i)) != 0
                && (mem_type.propertyFlags & required_flags) == required_flags
            {
                return Some(i as u32);
            }
        }
        None
    }

    fn alloc_staging(&self, size: u64) -> Result<(VkBuffer, VkDeviceMemory)> {
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            size,
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut buf: VkBuffer = 0;
        let rc = unsafe { (self.fns.create_buffer)(self.device, &bci, ptr::null(), &mut buf) };
        if rc != VK_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "staging vkCreateBuffer failed ({rc})"
            )));
        }

        let mut reqs = VkMemoryRequirements::default();
        unsafe {
            (self.fns.get_buffer_memory_requirements)(self.device, buf, &mut reqs);
        }
        let mem_idx = self
            .find_memory_type(
                reqs.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            )
            .ok_or_else(|| {
                unsafe { (self.fns.destroy_buffer)(self.device, buf, ptr::null()) };
                Up2pError::Backend("no HOST_VISIBLE|HOST_COHERENT memory type".to_string())
            })?;

        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: reqs.size,
            memoryTypeIndex: mem_idx,
        };
        let mut mem: VkDeviceMemory = 0;
        let rc = unsafe { (self.fns.allocate_memory)(self.device, &mai, ptr::null(), &mut mem) };
        if rc != VK_SUCCESS {
            unsafe { (self.fns.destroy_buffer)(self.device, buf, ptr::null()) };
            return Err(Up2pError::Backend(format!(
                "staging vkAllocateMemory failed ({rc})"
            )));
        }

        let rc = unsafe { (self.fns.bind_buffer_memory)(self.device, buf, mem, 0) };
        if rc != VK_SUCCESS {
            unsafe {
                (self.fns.free_memory)(self.device, mem, ptr::null());
                (self.fns.destroy_buffer)(self.device, buf, ptr::null());
            }
            return Err(Up2pError::Backend(format!(
                "staging vkBindBufferMemory failed ({rc})"
            )));
        }
        Ok((buf, mem))
    }

    fn free_staging(&self, buf: VkBuffer, mem: VkDeviceMemory) {
        unsafe {
            (self.fns.destroy_buffer)(self.device, buf, ptr::null());
            (self.fns.free_memory)(self.device, mem, ptr::null());
        }
    }

    fn submit_copy_sync(
        &self,
        src: VkBuffer,
        dst: VkBuffer,
        region: VkBufferCopy,
        wait_on: Option<&SyncToken>,
        export_sync_fd: bool,
    ) -> Result<SyncToken> {
        let _qguard = self.queue_lock.lock().unwrap();

        let mut wait_sem: VkSemaphore = 0;
        let mut signal_sem: VkSemaphore = 0;

        // Import incoming Linux sync_file into a temporary wait semaphore if present.
        if let (Some(SyncToken::SyncFile(sync_fd)), Some(import_fn)) =
            (wait_on, self.fns.import_semaphore_fd_khr)
        {
            let sci = VkSemaphoreCreateInfo {
                sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
            };
            let rc = unsafe {
                (self.fns.create_semaphore)(self.device, &sci, ptr::null(), &mut wait_sem)
            };
            if rc != VK_SUCCESS {
                return Err(Up2pError::Backend(format!(
                    "vkCreateSemaphore(wait) failed ({rc})"
                )));
            }
            let dup = sync_fd.try_clone()?;
            let import_info = VkImportSemaphoreFdInfoKHR {
                sType: VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
                pNext: ptr::null(),
                semaphore: wait_sem,
                flags: VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
                handleType: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
                fd: dup.as_raw_fd(),
            };
            let rc = unsafe { import_fn(self.device, &import_info) };
            if rc != VK_SUCCESS {
                unsafe { (self.fns.destroy_semaphore)(self.device, wait_sem, ptr::null()) };
                return Err(Up2pError::Backend(format!(
                    "vkImportSemaphoreFdKHR failed ({rc})"
                )));
            }
            // Vulkan took ownership of the duplicated fd on VK_SUCCESS.
            let _ = dup.into_owned_fd().into_raw_fd();
        }

        if export_sync_fd && self.has_sync_fd && self.fns.get_semaphore_fd_khr.is_some() {
            let export_ci = VkExportSemaphoreCreateInfo {
                sType: VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
                pNext: ptr::null(),
                handleTypes: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
            };
            let sci = VkSemaphoreCreateInfo {
                sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                pNext: (&export_ci as *const VkExportSemaphoreCreateInfo).cast(),
                flags: 0,
            };
            let rc = unsafe {
                (self.fns.create_semaphore)(self.device, &sci, ptr::null(), &mut signal_sem)
            };
            if rc != VK_SUCCESS {
                if wait_sem != 0 {
                    unsafe { (self.fns.destroy_semaphore)(self.device, wait_sem, ptr::null()) };
                }
                return Err(Up2pError::Backend(format!(
                    "vkCreateSemaphore(signal) failed ({rc})"
                )));
            }
        }

        let submit_res = (|| -> Result<SyncToken> {
            unsafe {
                let rc = (self.fns.reset_command_buffer)(self.cmd_buf, 0);
                if rc != VK_SUCCESS {
                    return Err(Up2pError::Backend(format!(
                        "vkResetCommandBuffer failed ({rc})"
                    )));
                }
                let begin = VkCommandBufferBeginInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    pNext: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    pInheritanceInfo: ptr::null(),
                };
                let rc = (self.fns.begin_command_buffer)(self.cmd_buf, &begin);
                if rc != VK_SUCCESS {
                    return Err(Up2pError::Backend(format!(
                        "vkBeginCommandBuffer failed ({rc})"
                    )));
                }
                (self.fns.cmd_copy_buffer)(self.cmd_buf, src, dst, 1, &region);
                let rc = (self.fns.end_command_buffer)(self.cmd_buf);
                if rc != VK_SUCCESS {
                    return Err(Up2pError::Backend(format!(
                        "vkEndCommandBuffer failed ({rc})"
                    )));
                }
                let rc = (self.fns.reset_fences)(self.device, 1, &self.fence);
                if rc != VK_SUCCESS {
                    return Err(Up2pError::Backend(format!("vkResetFences failed ({rc})")));
                }

                let wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
                let submit = VkSubmitInfo {
                    sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    pNext: ptr::null(),
                    waitSemaphoreCount: u32::from(wait_sem != 0),
                    pWaitSemaphores: if wait_sem != 0 {
                        &wait_sem
                    } else {
                        ptr::null()
                    },
                    pWaitDstStageMask: if wait_sem != 0 {
                        &wait_stage
                    } else {
                        ptr::null()
                    },
                    commandBufferCount: 1,
                    pCommandBuffers: &self.cmd_buf,
                    signalSemaphoreCount: u32::from(signal_sem != 0),
                    pSignalSemaphores: if signal_sem != 0 {
                        &signal_sem
                    } else {
                        ptr::null()
                    },
                };
                let rc = (self.fns.queue_submit)(self.queue, 1, &submit, self.fence);
                if rc != VK_SUCCESS {
                    return Err(Up2pError::Backend(format!("vkQueueSubmit failed ({rc})")));
                }

                let token = if signal_sem != 0 {
                    let get_fd = self.fns.get_semaphore_fd_khr.unwrap();
                    let gfi = VkSemaphoreGetFdInfoKHR {
                        sType: VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
                        pNext: ptr::null(),
                        semaphore: signal_sem,
                        handleType: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
                    };
                    let mut raw_fd: i32 = -1;
                    let rc = get_fd(self.device, &gfi, &mut raw_fd);
                    if rc == VK_SUCCESS && raw_fd >= 0 {
                        // SAFETY: Kernel/driver returned ownership of a fresh sync_file fd.
                        let owned = OwnedFd::from_raw_fd(raw_fd);
                        SyncToken::SyncFile(SyncFileFd::from_owned_fd(owned))
                    } else {
                        SyncToken::Immediate
                    }
                } else {
                    SyncToken::Immediate
                };

                // Wait for fence so reusable command buffer and temporary semaphores are safe to recycle.
                let rc = (self.fns.wait_for_fences)(self.device, 1, &self.fence, VK_TRUE, u64::MAX);
                if rc != VK_SUCCESS {
                    return Err(Up2pError::Backend(format!("vkWaitForFences failed ({rc})")));
                }
                Ok(token)
            }
        })();

        if wait_sem != 0 {
            unsafe { (self.fns.destroy_semaphore)(self.device, wait_sem, ptr::null()) };
        }
        if signal_sem != 0 {
            unsafe { (self.fns.destroy_semaphore)(self.device, signal_sem, ptr::null()) };
        }
        submit_res
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.fns.queue_wait_idle)(self.queue);
        }
        if let Ok(mut guard) = self.state.lock() {
            for (_, alloc) in guard.buffers.drain() {
                unsafe {
                    (self.fns.destroy_buffer)(self.device, alloc.buffer, ptr::null());
                    (self.fns.free_memory)(self.device, alloc.memory, ptr::null());
                }
            }
            for (_, alloc) in guard.peer_maps.drain() {
                unsafe {
                    (self.fns.destroy_buffer)(self.device, alloc.buffer, ptr::null());
                    (self.fns.free_memory)(self.device, alloc.memory, ptr::null());
                }
            }
        }
        unsafe {
            (self.fns.destroy_fence)(self.device, self.fence, ptr::null());
            (self.fns.destroy_command_pool)(self.device, self.cmd_pool, ptr::null());
            (self.fns.destroy_device)(self.device, ptr::null());
        }
    }
}

impl GpuDevice for VulkanDevice {
    fn info(&self) -> &GpuInfo {
        &self.info
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
            sync_file_interop: self.has_sync_fd,
            posted_peer_write: true,
        }
    }

    fn alloc_vram(&self, size_bytes: u64) -> Result<BufferId> {
        if size_bytes == 0 {
            return Err(Up2pError::InvalidArgument(
                "allocation size must be > 0".to_string(),
            ));
        }
        let ext_buf = VkExternalMemoryBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: (&ext_buf as *const VkExternalMemoryBufferCreateInfo).cast(),
            flags: 0,
            size: size_bytes,
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };

        let mut buffer: VkBuffer = 0;
        let rc = unsafe { (self.fns.create_buffer)(self.device, &bci, ptr::null(), &mut buffer) };
        if rc != VK_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "vkCreateBuffer(dma-buf) failed ({rc})"
            )));
        }

        let mut reqs = VkMemoryRequirements::default();
        unsafe {
            (self.fns.get_buffer_memory_requirements)(self.device, buffer, &mut reqs);
        }
        let mem_idx = self
            .find_memory_type(reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            .or_else(|| self.find_memory_type(reqs.memoryTypeBits, 0))
            .ok_or_else(|| {
                unsafe { (self.fns.destroy_buffer)(self.device, buffer, ptr::null()) };
                Up2pError::Backend("no suitable Vulkan memory type for dma-buf export".to_string())
            })?;

        let dedicated = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: ptr::null(),
            image: 0,
            buffer,
        };
        let export_info = VkExportMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            pNext: (&dedicated as *const VkMemoryDedicatedAllocateInfo).cast(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&export_info as *const VkExportMemoryAllocateInfo).cast(),
            allocationSize: reqs.size,
            memoryTypeIndex: mem_idx,
        };
        let mut memory: VkDeviceMemory = 0;
        let rc = unsafe { (self.fns.allocate_memory)(self.device, &mai, ptr::null(), &mut memory) };
        if rc != VK_SUCCESS {
            unsafe { (self.fns.destroy_buffer)(self.device, buffer, ptr::null()) };
            return Err(Up2pError::Backend(format!(
                "vkAllocateMemory(dma-buf export) failed ({rc})"
            )));
        }

        let rc = unsafe { (self.fns.bind_buffer_memory)(self.device, buffer, memory, 0) };
        if rc != VK_SUCCESS {
            unsafe {
                (self.fns.free_memory)(self.device, memory, ptr::null());
                (self.fns.destroy_buffer)(self.device, buffer, ptr::null());
            }
            return Err(Up2pError::Backend(format!(
                "vkBindBufferMemory failed ({rc})"
            )));
        }

        let mut guard = self.state.lock().unwrap();
        guard.next_buf_id += 1;
        let id = BufferId(guard.next_buf_id);
        guard.buffers.insert(
            id,
            VkBufferAlloc {
                buffer,
                memory,
                size_bytes,
            },
        );
        Ok(id)
    }

    fn free_vram(&self, buf: BufferId) -> Result<()> {
        let alloc = self
            .state
            .lock()
            .unwrap()
            .buffers
            .remove(&buf)
            .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {buf:?}")))?;
        unsafe {
            (self.fns.destroy_buffer)(self.device, alloc.buffer, ptr::null());
            (self.fns.free_memory)(self.device, alloc.memory, ptr::null());
        }
        Ok(())
    }

    fn write_host(&self, dst: BufferId, dst_offset: u64, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let dst_buf = {
            let guard = self.state.lock().unwrap();
            let a = guard
                .buffers
                .get(&dst)
                .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {dst:?}")))?;
            if dst_offset.saturating_add(src.len() as u64) > a.size_bytes {
                return Err(Up2pError::InvalidArgument(
                    "write_host out of bounds".to_string(),
                ));
            }
            a.buffer
        };

        let len = src.len() as u64;
        let (stg_buf, stg_mem) = self.alloc_staging(len)?;
        let res = (|| -> Result<()> {
            let mut ptr_data: *mut c_void = ptr::null_mut();
            let rc =
                unsafe { (self.fns.map_memory)(self.device, stg_mem, 0, len, 0, &mut ptr_data) };
            if rc != VK_SUCCESS {
                return Err(Up2pError::Backend(format!("vkMapMemory failed ({rc})")));
            }
            // SAFETY: Staging memory is mapped for `len == src.len()` bytes.
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), ptr_data.cast::<u8>(), src.len());
                (self.fns.unmap_memory)(self.device, stg_mem);
            }
            let _ = self.submit_copy_sync(
                stg_buf,
                dst_buf,
                VkBufferCopy {
                    srcOffset: 0,
                    dstOffset: dst_offset,
                    size: len,
                },
                None,
                false,
            )?;
            Ok(())
        })();
        self.free_staging(stg_buf, stg_mem);
        res
    }

    fn read_host(&self, src: BufferId, src_offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let src_buf = {
            let guard = self.state.lock().unwrap();
            let a = guard
                .buffers
                .get(&src)
                .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {src:?}")))?;
            if src_offset.saturating_add(dst.len() as u64) > a.size_bytes {
                return Err(Up2pError::InvalidArgument(
                    "read_host out of bounds".to_string(),
                ));
            }
            a.buffer
        };

        let len = dst.len() as u64;
        let (stg_buf, stg_mem) = self.alloc_staging(len)?;
        let res = (|| -> Result<()> {
            let _ = self.submit_copy_sync(
                src_buf,
                stg_buf,
                VkBufferCopy {
                    srcOffset: src_offset,
                    dstOffset: 0,
                    size: len,
                },
                None,
                false,
            )?;
            let mut ptr_data: *mut c_void = ptr::null_mut();
            let rc =
                unsafe { (self.fns.map_memory)(self.device, stg_mem, 0, len, 0, &mut ptr_data) };
            if rc != VK_SUCCESS {
                return Err(Up2pError::Backend(format!("vkMapMemory failed ({rc})")));
            }
            // SAFETY: Staging memory is mapped for `len == dst.len()` bytes.
            unsafe {
                ptr::copy_nonoverlapping(ptr_data.cast::<u8>(), dst.as_mut_ptr(), dst.len());
                (self.fns.unmap_memory)(self.device, stg_mem);
            }
            Ok(())
        })();
        self.free_staging(stg_buf, stg_mem);
        res
    }

    fn export_buffer(&self, buf: BufferId) -> Result<ExportedMemory> {
        let (memory, size_bytes) = {
            let guard = self.state.lock().unwrap();
            let a = guard
                .buffers
                .get(&buf)
                .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {buf:?}")))?;
            (a.memory, a.size_bytes)
        };

        let gfi = VkMemoryGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            pNext: ptr::null(),
            memory,
            handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let mut raw_fd: i32 = -1;
        let rc = unsafe { (self.fns.get_memory_fd_khr)(self.device, &gfi, &mut raw_fd) };
        if rc != VK_SUCCESS || raw_fd < 0 {
            return Err(Up2pError::Backend(format!(
                "vkGetMemoryFdKHR(DMA_BUF) failed ({rc})"
            )));
        }
        // SAFETY: Vulkan allocated and returned ownership of a fresh `dma-buf` fd.
        let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        Ok(ExportedMemory::DmaBuf(DmaBufFd::from_owned_fd(
            owned, size_bytes,
        )))
    }

    fn import_peer_buffer(&self, exported: &ExportedMemory) -> Result<PeerMappingId> {
        let ExportedMemory::DmaBuf(dmabuf) = exported else {
            return Err(Up2pError::Unsupported(
                "VulkanDevice only imports ExportedMemory::DmaBuf".to_string(),
            ));
        };
        let size_bytes = dmabuf.size_bytes();
        let dup = dmabuf.try_clone()?;

        let mut fd_props = VkMemoryFdPropertiesKHR {
            sType: VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
            pNext: ptr::null_mut(),
            memoryTypeBits: 0,
        };
        let rc = unsafe {
            (self.fns.get_memory_fd_properties_khr)(
                self.device,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                dup.as_raw_fd(),
                &mut fd_props,
            )
        };
        if rc != VK_SUCCESS {
            return Err(Up2pError::P2pUnavailable {
                src: self.info.bdf.clone(),
                dst: "peer-dmabuf".to_string(),
                reason: format!("vkGetMemoryFdPropertiesKHR failed ({rc})"),
            });
        }

        let ext_buf = VkExternalMemoryBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: (&ext_buf as *const VkExternalMemoryBufferCreateInfo).cast(),
            flags: 0,
            size: size_bytes,
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        let rc = unsafe { (self.fns.create_buffer)(self.device, &bci, ptr::null(), &mut buffer) };
        if rc != VK_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "import vkCreateBuffer failed ({rc})"
            )));
        }

        let mut reqs = VkMemoryRequirements::default();
        unsafe {
            (self.fns.get_buffer_memory_requirements)(self.device, buffer, &mut reqs);
        }
        let allowed_bits = reqs.memoryTypeBits & fd_props.memoryTypeBits;
        let mem_idx = self
            .find_memory_type(allowed_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            .or_else(|| self.find_memory_type(allowed_bits, 0))
            .ok_or_else(|| {
                unsafe { (self.fns.destroy_buffer)(self.device, buffer, ptr::null()) };
                Up2pError::P2pUnavailable {
                    src: self.info.bdf.clone(),
                    dst: "peer-dmabuf".to_string(),
                    reason: format!(
                        "no compatible Vulkan memory type (buf_bits=0x{:x}, fd_bits=0x{:x})",
                        reqs.memoryTypeBits, fd_props.memoryTypeBits
                    ),
                }
            })?;

        let dedicated = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: ptr::null(),
            image: 0,
            buffer,
        };
        let import_info = VkImportMemoryFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            pNext: (&dedicated as *const VkMemoryDedicatedAllocateInfo).cast(),
            handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            fd: dup.as_raw_fd(),
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&import_info as *const VkImportMemoryFdInfoKHR).cast(),
            allocationSize: reqs.size.max(size_bytes),
            memoryTypeIndex: mem_idx,
        };
        let mut memory: VkDeviceMemory = 0;
        let rc = unsafe { (self.fns.allocate_memory)(self.device, &mai, ptr::null(), &mut memory) };
        if rc != VK_SUCCESS {
            unsafe { (self.fns.destroy_buffer)(self.device, buffer, ptr::null()) };
            return Err(Up2pError::P2pUnavailable {
                src: self.info.bdf.clone(),
                dst: "peer-dmabuf".to_string(),
                reason: format!("vkAllocateMemory(import dma-buf) failed ({rc})"),
            });
        }
        // Vulkan owns `dup` after VK_SUCCESS; prevent Rust from closing it.
        let _ = dup.into_owned_fd().into_raw_fd();

        let rc = unsafe { (self.fns.bind_buffer_memory)(self.device, buffer, memory, 0) };
        if rc != VK_SUCCESS {
            unsafe {
                (self.fns.free_memory)(self.device, memory, ptr::null());
                (self.fns.destroy_buffer)(self.device, buffer, ptr::null());
            }
            return Err(Up2pError::Backend(format!(
                "import vkBindBufferMemory failed ({rc})"
            )));
        }

        let mut guard = self.state.lock().unwrap();
        guard.next_map_id += 1;
        let id = PeerMappingId(guard.next_map_id);
        guard.peer_maps.insert(
            id,
            VkBufferAlloc {
                buffer,
                memory,
                size_bytes,
            },
        );
        Ok(id)
    }

    fn unmap_peer_buffer(&self, mapping: PeerMappingId) -> Result<()> {
        let alloc = self
            .state
            .lock()
            .unwrap()
            .peer_maps
            .remove(&mapping)
            .ok_or_else(|| {
                Up2pError::InvalidArgument(format!("unknown peer mapping {mapping:?}"))
            })?;
        unsafe {
            (self.fns.destroy_buffer)(self.device, alloc.buffer, ptr::null());
            (self.fns.free_memory)(self.device, alloc.memory, ptr::null());
        }
        Ok(())
    }

    fn copy_to_peer(
        &self,
        src: BufferId,
        src_offset: u64,
        dst_peer: PeerMappingId,
        dst_offset: u64,
        len: u64,
        wait_on: Option<&SyncToken>,
    ) -> Result<SyncToken> {
        let (src_buf, dst_buf) = {
            let guard = self.state.lock().unwrap();
            let s = guard
                .buffers
                .get(&src)
                .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown src buffer {src:?}")))?;
            let d = guard.peer_maps.get(&dst_peer).ok_or_else(|| {
                Up2pError::InvalidArgument(format!("unknown peer mapping {dst_peer:?}"))
            })?;
            if src_offset.saturating_add(len) > s.size_bytes {
                return Err(Up2pError::InvalidArgument(
                    "copy_to_peer src range out of bounds".to_string(),
                ));
            }
            if dst_offset.saturating_add(len) > d.size_bytes {
                return Err(Up2pError::InvalidArgument(
                    "copy_to_peer dst range out of bounds".to_string(),
                ));
            }
            (s.buffer, d.buffer)
        };

        self.submit_copy_sync(
            src_buf,
            dst_buf,
            VkBufferCopy {
                srcOffset: src_offset,
                dstOffset: dst_offset,
                size: len,
            },
            wait_on,
            true,
        )
    }

    fn synchronize(&self) -> Result<()> {
        let _qguard = self.queue_lock.lock().unwrap();
        let rc = unsafe { (self.fns.queue_wait_idle)(self.queue) };
        if rc != VK_SUCCESS {
            return Err(Up2pError::Backend(format!("vkQueueWaitIdle failed ({rc})")));
        }
        Ok(())
    }
}

fn enumerate_device_extensions(
    inst: &VulkanInstance,
    pdev: VkPhysicalDevice,
) -> Result<HashSet<String>> {
    let mut count: u32 = 0;
    let rc = unsafe {
        (inst.enumerate_device_extension_properties)(pdev, ptr::null(), &mut count, ptr::null_mut())
    };
    if rc != VK_SUCCESS {
        return Err(Up2pError::Backend(format!(
            "vkEnumerateDeviceExtensionProperties count failed ({rc})"
        )));
    }
    let mut props = vec![
        VkExtensionProperties {
            extensionName: [0u8; VK_MAX_EXTENSION_NAME_SIZE],
            specVersion: 0,
        };
        count as usize
    ];
    let rc = unsafe {
        (inst.enumerate_device_extension_properties)(
            pdev,
            ptr::null(),
            &mut count,
            props.as_mut_ptr(),
        )
    };
    if rc != VK_SUCCESS {
        return Err(Up2pError::Backend(format!(
            "vkEnumerateDeviceExtensionProperties failed ({rc})"
        )));
    }
    Ok(props
        .into_iter()
        .take(count as usize)
        .map(|p| {
            let end = p
                .extensionName
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(p.extensionName.len());
            String::from_utf8_lossy(&p.extensionName[..end]).into_owned()
        })
        .collect())
}

fn pick_transfer_queue_family(inst: &VulkanInstance, pdev: VkPhysicalDevice) -> Result<u32> {
    let mut count: u32 = 0;
    unsafe {
        (inst.get_physical_device_queue_family_properties)(pdev, &mut count, ptr::null_mut());
    }
    if count == 0 {
        return Err(Up2pError::Backend(
            "device has 0 queue families".to_string(),
        ));
    }
    let mut qprops = vec![VkQueueFamilyProperties::default(); count as usize];
    unsafe {
        (inst.get_physical_device_queue_family_properties)(pdev, &mut count, qprops.as_mut_ptr());
    }

    // Prefer a dedicated TRANSFER/DMA engine queue (TRANSFER without GRAPHICS/COMPUTE).
    if let Some((idx, _)) = qprops.iter().enumerate().find(|(_, q)| {
        q.queueCount > 0
            && (q.queueFlags & VK_QUEUE_TRANSFER_BIT) != 0
            && (q.queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == 0
    }) {
        return Ok(idx as u32);
    }
    // Otherwise any queue supporting TRANSFER, COMPUTE, or GRAPHICS (Vulkan spec guarantees transfer).
    if let Some((idx, _)) = qprops.iter().enumerate().find(|(_, q)| {
        q.queueCount > 0
            && (q.queueFlags
                & (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT))
                != 0
    }) {
        return Ok(idx as u32);
    }
    Err(Up2pError::Backend(
        "no transfer-capable Vulkan queue family".to_string(),
    ))
}

fn load_device_fns(
    inst: &VulkanInstance,
    device: VkDevice,
    has_sync_fd: bool,
) -> Result<DeviceFns> {
    unsafe fn load_opt<T: Copy>(inst: &VulkanInstance, device: VkDevice, name: &CStr) -> Option<T> {
        let f = unsafe { (inst.get_device_proc_addr)(device, name.as_ptr()) }?;
        Some(unsafe { std::mem::transmute_copy::<PFN_vkVoidFunction, T>(&f) })
    }

    macro_rules! load_dev {
        ($name:literal) => {
            unsafe {
                load_opt(
                    inst,
                    device,
                    CStr::from_bytes_with_nul_unchecked(concat!($name, "\0").as_bytes()),
                )
            }
            .ok_or_else(|| Up2pError::Backend(format!("missing device fn {}", $name)))?
        };
    }

    Ok(DeviceFns {
        destroy_device: load_dev!("vkDestroyDevice"),
        get_device_queue: load_dev!("vkGetDeviceQueue"),
        create_buffer: load_dev!("vkCreateBuffer"),
        destroy_buffer: load_dev!("vkDestroyBuffer"),
        get_buffer_memory_requirements: load_dev!("vkGetBufferMemoryRequirements"),
        allocate_memory: load_dev!("vkAllocateMemory"),
        free_memory: load_dev!("vkFreeMemory"),
        bind_buffer_memory: load_dev!("vkBindBufferMemory"),
        map_memory: load_dev!("vkMapMemory"),
        unmap_memory: load_dev!("vkUnmapMemory"),
        get_memory_fd_khr: load_dev!("vkGetMemoryFdKHR"),
        get_memory_fd_properties_khr: load_dev!("vkGetMemoryFdPropertiesKHR"),
        create_command_pool: load_dev!("vkCreateCommandPool"),
        destroy_command_pool: load_dev!("vkDestroyCommandPool"),
        allocate_command_buffers: load_dev!("vkAllocateCommandBuffers"),
        begin_command_buffer: load_dev!("vkBeginCommandBuffer"),
        end_command_buffer: load_dev!("vkEndCommandBuffer"),
        reset_command_buffer: load_dev!("vkResetCommandBuffer"),
        cmd_copy_buffer: load_dev!("vkCmdCopyBuffer"),
        queue_submit: load_dev!("vkQueueSubmit"),
        queue_wait_idle: load_dev!("vkQueueWaitIdle"),
        create_fence: load_dev!("vkCreateFence"),
        destroy_fence: load_dev!("vkDestroyFence"),
        wait_for_fences: load_dev!("vkWaitForFences"),
        reset_fences: load_dev!("vkResetFences"),
        create_semaphore: load_dev!("vkCreateSemaphore"),
        destroy_semaphore: load_dev!("vkDestroySemaphore"),
        get_semaphore_fd_khr: if has_sync_fd {
            unsafe { load_opt(inst, device, c"vkGetSemaphoreFdKHR") }
        } else {
            None
        },
        import_semaphore_fd_khr: if has_sync_fd {
            unsafe { load_opt(inst, device, c"vkImportSemaphoreFdKHR") }
        } else {
            None
        },
    })
}
