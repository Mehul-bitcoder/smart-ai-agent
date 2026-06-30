import React, { useState } from "react";
import { motion } from "framer-motion";
import ProductCard from "./ProductCard";
import ProductSelectionManager from "./ProductSelectionManager";
import {
  Carousel,
  CarouselContent,
  CarouselItem,
  CarouselNext,
  CarouselPrevious,
} from "./ui/carousel";

interface Product {
  name: string;
  price: string;
  url: string;
  featuredImg?: string;
  discounted_price?: string;
  discount_percentage?: string;
  description?: string;
  product_id?: string;
  category?: string;
  brand?: string;
  material?: string;
  // Add metadata field for backend data
  metadata?: {
    product_image?: string;
    [key: string]: any;
  };
}

interface ProductResponseData {
  type: string;
  summary?: string;
  message?: string;
  products: Product[];
}

interface ProductResponseProps {
  data: ProductResponseData;
  timestamp: Date;
  onCategoryClick?: (category: string) => void;
  userQuery?: string;
  onProductSelect?: (product: Product, selected: boolean) => void;
  selectedProducts?: Product[];
  onProductViewChange?: (view: "search" | "selection" | "details") => void;
}

// Helper function to transform backend product data to frontend format
const transformProductData = (backendProduct: any): Product => {
  console.log("Transform input:", backendProduct);
  console.log("Transform metadata:", backendProduct.metadata);
  console.log(
    "Transform product_image:",
    backendProduct.metadata?.product_image
  );

  const transformed = {
    name: backendProduct.title || backendProduct.name || "Untitled Product",
    price: backendProduct.price || "0",
    url: backendProduct.url || backendProduct.metadata?.url || "#",
    featuredImg: backendProduct.metadata?.product_image || null, // Only use metadata.product_image
    discounted_price:
      backendProduct.discounted_price ||
      backendProduct.metadata?.discounted_price,
    discount_percentage: backendProduct.discount_percentage,
    description:
      backendProduct.description || backendProduct.metadata?.description || "",
    product_id:
      backendProduct.product_id ||
      backendProduct.metadata?.product_id ||
      backendProduct.id ||
      "",
    category:
      backendProduct.category || backendProduct.metadata?.category || "",
    brand: backendProduct.brand || backendProduct.metadata?.brand_name || "",
    material:
      backendProduct.material ||
      backendProduct.metadata?.primary_material ||
      "",
    metadata: backendProduct.metadata || {},
  };

  console.log("Transform output:", transformed);
  return transformed;
};

// Shadcn Carousel Component
const ProductCarousel: React.FC<{
  products: Product[];
  onProductSelect?: (product: Product) => void;
  selectedProducts?: Product[];
}> = ({ products, onProductSelect, selectedProducts = [] }) => {
  const [api, setApi] = React.useState<any>(null);
  const [current, setCurrent] = React.useState(0);
  const [count, setCount] = React.useState(0);

  React.useEffect(() => {
    if (!api) {
      return;
    }

    setCount(api.scrollSnapList().length);
    setCurrent(api.selectedScrollSnap() + 1);

    api.on("select", () => {
      setCurrent(api.selectedScrollSnap() + 1);
    });
  }, [api]);

  return (
    <div className="relative w-full">
      <Carousel
        setApi={setApi}
        className="w-full"
        opts={{
          align: "start",
          loop: false,
        }}
      >
        <CarouselContent className="!-ml-0 gap-4">
          {products.map((product, index) => {
            const isSelected = selectedProducts.some(
              (p) => p.product_id === product.product_id
            );

            return (
              <CarouselItem
                key={product.product_id || index}
                className="!pl-0 basis-full sm:basis-1/2 lg:basis-1/3 pr-4"
              >
                <ProductCard
                  product={product}
                  index={index}
                  isSelected={isSelected}
                  onSelect={(product, selected) => {
                    if (onProductSelect && selected) {
                      onProductSelect(product);
                    }
                  }}
                  showSelection={true}
                />
              </CarouselItem>
            );
          })}
        </CarouselContent>

        {/* Navigation Buttons */}
        <CarouselPrevious className="!translate-y-0 absolute left-1 sm:left-2 top-1/2 z-10 w-8 h-8 sm:w-10 sm:h-10 bg-white dark:bg-gray-800 rounded-full shadow-lg border border-gray-200 dark:border-gray-600" />
        <CarouselNext className="!translate-y-0 absolute right-1 sm:right-2 top-1/2 z-10 w-8 h-8 sm:w-10 sm:h-10 bg-white dark:bg-gray-800 rounded-full shadow-lg border border-gray-200 dark:border-gray-600" />

        {/* Dots Indicator */}
        {count > 1 && (
          <div className="flex justify-center mt-4 sm:mt-6 space-x-1 sm:space-x-2">
            {Array.from({ length: count }, (_, i) => (
              <button
                key={i}
                onClick={() => api?.scrollTo(i)}
                className={`w-2 h-2 sm:w-3 sm:h-3 rounded-full transition-colors duration-200 ${
                  current === i + 1
                    ? "bg-primary-500"
                    : "bg-gray-300 dark:bg-gray-600"
                }`}
              />
            ))}
          </div>
        )}
      </Carousel>
    </div>
  );
};

const ProductResponse: React.FC<ProductResponseProps> = ({
  data,
  timestamp,
  onCategoryClick,
  userQuery,
  onProductSelect,
  selectedProducts: externalSelectedProducts = [],
  onProductViewChange,
}) => {
  // Debug logging
  console.log("ProductResponse received data:", data);
  console.log("Products array:", data.products);
  console.log("First product:", data.products[0]);

  // New state for selection mode
  const [viewMode, setViewMode] = useState<"search" | "selection">("search");
  const [localSelectedProducts, setLocalSelectedProducts] = useState<Product[]>(
    []
  );

  // Use external selected products if provided, otherwise use local state
  const selectedProducts =
    externalSelectedProducts.length > 0
      ? externalSelectedProducts
      : localSelectedProducts;

  // Extract budget from user query
  const extractBudget = (query: string): number | null => {
    const budgetMatch =
      query.match(/under\s*(\d+)/i) ||
      query.match(/(\d+)\s*k/i) ||
      query.match(/(\d+)/);
    if (budgetMatch) {
      let budget = parseInt(budgetMatch[1]);
      if (query.toLowerCase().includes("k")) {
        budget *= 1000;
      }
      return budget;
    }
    return null;
  };

  const originalBudget = userQuery ? extractBudget(userQuery) : null;
  const [shouldUseCarousel, setShouldUseCarousel] = useState(false);

  // Responsive carousel decision
  React.useEffect(() => {
    const updateCarouselDecision = () => {
      setShouldUseCarousel(
        data.products.length > 4 && window.innerWidth >= 640
      );
    };

    updateCarouselDecision();
    window.addEventListener("resize", updateCarouselDecision);
    return () => window.removeEventListener("resize", updateCarouselDecision);
  }, [data.products.length]);

  // Handle product selection
  const handleProductSelect = (product: Product) => {
    if (onProductSelect) {
      // Use external handler if provided
      onProductSelect(product, true);
    } else {
      // Use local state if no external handler
      setLocalSelectedProducts((prev) => {
        const isAlreadySelected = prev.some(
          (p) => p.product_id === product.product_id
        );
        if (isAlreadySelected) {
          return prev.filter((p) => p.product_id !== product.product_id);
        } else {
          return [...prev, product];
        }
      });
    }
  };

  // Handle switching to selection mode
  const handleEnterSelectionMode = () => {
    setViewMode("selection");
    if (onProductViewChange) {
      onProductViewChange("selection");
    }
  };

  // Handle going back to search results
  const handleBackToSearch = () => {
    setViewMode("search");
    if (onProductViewChange) {
      onProductViewChange("search");
    }
  };

  // Handle clearing selection
  const handleClearSelection = () => {
    if (externalSelectedProducts.length > 0) {
      // If using external state, notify parent to clear
      if (onProductSelect) {
        externalSelectedProducts.forEach((product) => {
          onProductSelect(product, false);
        });
      }
    } else {
      // Clear local state
      setLocalSelectedProducts([]);
    }
  };

  // If in selection mode, show the ProductSelectionManager
  if (viewMode === "selection") {
    return (
      <ProductSelectionManager
        products={data.products.map(transformProductData)}
        onProductSelect={handleProductSelect}
        onBackToSearch={handleBackToSearch}
        onClearSelection={handleClearSelection}
        selectedProducts={selectedProducts}
        maxSelections={5}
      />
    );
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -12 }}
      transition={{ duration: 0.25, ease: "easeOut" }}
      className="w-full max-w-full"
    >
      {/* Compact Header */}
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs uppercase tracking-wide text-gray-500 dark:text-gray-400">
          Products
        </span>
        {data.products.length > 0 && (
          <button
            onClick={handleEnterSelectionMode}
            className="text-xs text-blue-600 dark:text-blue-300 hover:underline"
          >
            Select
          </button>
        )}
      </div>

      {/* Optional one-line summary */}
      {(data.message || data.summary) && (
        <div className="text-sm text-gray-700 dark:text-gray-300 mb-2">
          {data.message || data.summary}
        </div>
      )}

      {/* Products Display */}
      {data.products.length > 0 ? (
        <div className="mb-2">
          {shouldUseCarousel ? (
            <div className="w-full overflow-hidden">
              <ProductCarousel
                products={data.products.map(transformProductData)}
                onProductSelect={handleProductSelect}
                selectedProducts={selectedProducts}
              />
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3">
              {data.products.map((backendProduct, index) => {
                const product = transformProductData(backendProduct);
                const isSelected = selectedProducts.some(
                  (p) => p.product_id === product.product_id
                );

                return (
                  <ProductCard
                    key={product.product_id || index}
                    product={product}
                    index={index}
                    isSelected={isSelected}
                    onSelect={(product, selected) => {
                      if (selected) {
                        handleProductSelect(product);
                      }
                    }}
                    showSelection={true}
                  />
                );
              })}
            </div>
          )}
        </div>
      ) : (
        <div className="rounded-xl p-4 border border-yellow-200 dark:border-yellow-700/40 bg-yellow-50/50 dark:bg-yellow-900/10">
          <div className="text-sm text-gray-700 dark:text-gray-300 mb-2">
            {data.message ||
              data.summary ||
              "We couldn't find any products matching your criteria."}
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              onClick={() =>
                onCategoryClick && onCategoryClick("show me all products")
              }
              className="px-3 py-1.5 text-xs bg-custom-purple hover:bg-custom-purple-dark text-white rounded-md"
            >
              Show All Products
            </button>
            {originalBudget && (
              <button
                onClick={() => {
                  if (onCategoryClick) {
                    const categoryMatch = userQuery?.match(
                      /(bedside\s*table|sofa|curtain|rug|fabric)/i
                    );
                    const category = categoryMatch
                      ? categoryMatch[1]
                      : "products";
                    onCategoryClick(`show me ${category} ${originalBudget}`);
                  }
                }}
                className="px-3 py-1.5 text-xs bg-gray-200 dark:bg-gray-700 text-gray-800 dark:text-gray-200 rounded-md"
              >
                Try Budget {originalBudget}
              </button>
            )}
          </div>
        </div>
      )}

      {/* Timestamp */}
      <div className="text-[11px] text-gray-500 dark:text-gray-400 mt-1">
        {timestamp.toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        })}
      </div>
    </motion.div>
  );
};

export default ProductResponse;
